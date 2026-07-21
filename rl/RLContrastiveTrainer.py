# RLContrastiveTrainer.py
import torch
import torch.nn.functional as F
import numpy as np
from collections import deque
from torch.cuda.amp import autocast
from .StateExtractor import StateExtractor
from .ActionSelector import AdaptiveStrategySelector
from pytorch_metric_learning import miners, losses, distances
import time
import logging
LOGGER = logging.getLogger()

class RLContrastiveTrainer:
    """RL增强的对比学习训练器 - 集成StateExtractor和ActionSelector"""

    def __init__(self, encoder, infoNCE_tau, agg_mode="cls", batch_size=128,
                 use_rl=True, rl_config=None):
        """
        参数:
            encoder: 句子编码器
            agg_mode: 池化方式 ("cls", "mean", "mean_std")
            batch_size: 批次大小
            use_rl: 是否使用RL
            rl_config: RL配置字典
        """
        self.encoder = encoder
        self.agg_mode = agg_mode
        self.batch_size = batch_size
        self.use_rl = use_rl
        self.infoNCE_tau = infoNCE_tau
        self.loss = losses.NTXentLoss(temperature=self.infoNCE_tau)

        # RL配置
        self.rl_config = rl_config or {}
        self.rl_version = self.rl_config.get('version', 'v9')
        self.loss_mode = self.rl_config.get('loss_mode', 'selective')
        self.threshold_cfg = self.rl_config.get('threshold_action', {})
        # RL 动作是否参与 loss 计算；默认关闭，encoder 始终走标准 InfoNCE（与 train.py 一致）
        self.rl_affects_loss = self.rl_config.get('affect_loss', False)

        # Strong baseline: 预定义线性 hardness 阈值调度（无 RL Agent）
        self.hardness_scheduler_cfg = self.rl_config.get('hardness_scheduler')
        self.use_hardness_scheduler = bool(self.hardness_scheduler_cfg)

        # RL组件
        if self.use_rl:
            self._init_rl_components()

        # 训练状态
        self.global_step = 0
        self.current_epoch = 0
        self.total_epochs = 0

        # 历史记录
        self.training_history = []
        self.loss_history = []
        self.reward_history = []
        self.threshold_history = []
        self.loss_ema = None
        self.loss_delta_ema = 0.0
        self.reward_ema = 0.0
        self.sts_margin_ema = None
        self._loss_ema_beta = 0.9
        self._reward_ema_beta = 0.85
        self._sts_margin_beta = 0.92
        self._grad_align_ema = 1.0
        self._loss_ema_init = float(
            (self.hardness_scheduler_cfg or {}).get('loss_ema_init', 5.0)
        )

    def _init_rl_components(self):
        """初始化RL组件"""
        # 状态提取器
        state_extractor_config = self.rl_config.get('state_extractor', {})
        self.state_extractor = StateExtractor(
            batch_size=self.batch_size,
            embedding_dim=state_extractor_config.get('vector_dim'), # 768
            config=state_extractor_config
        )
        # 动作选择器
        action_selector_config = self.rl_config.get('action_selector', {})
        # 过大的 K 会让 hard mining 过激；限制在 32 以内
        action_selector_config['k_per_anchor'] = min(
            action_selector_config.get('k_per_anchor', 32),
            max(4, min(32, self.batch_size // 4)),
        )
        se = self.state_extractor
        mode = se.state_mode
        pair_dim = se.pair_state_dim if mode in ('hybrid', 'attention') else 0
        num_pairs = se.top_k_pairs if mode == 'attention' else (1 if mode == 'hybrid' else 0)
        if mode == 'attention':
            action_selector_config['use_attention'] = True
            action_selector_config['num_pairs'] = num_pairs
        self.action_selector = AdaptiveStrategySelector(
            state_dim=se.STATE_DIM,
            config=action_selector_config,
            global_dim=se.global_dim,
            pair_dim=pair_dim,
            num_pairs=num_pairs,
        )

        # RL训练参数
        self.rl_training_params = {
            'epsilon': self.rl_config.get('epsilon_start', 0.1),
            'gamma': self.rl_config.get('gamma', 0.95),
            'learning_rate': self.rl_config.get('learning_rate', 1e-4)
        }

    def _get_batch_labels(self, device):
        labels = torch.arange(self.batch_size, device=device)
        return torch.cat([labels, labels], dim=0)

    def _build_invalid_negative_mask(self, labels, device):
        """构建不可作为负样本的掩码（自身、正样本对）"""
        batch_size = self.batch_size
        total_samples = 2 * batch_size

        pos_partner = torch.arange(total_samples, device=device)
        pos_partner[:batch_size] = torch.arange(batch_size, device=device) + batch_size
        pos_partner[batch_size:] = torch.arange(batch_size, device=device)

        row_idx = torch.arange(total_samples, device=device).unsqueeze(1)
        col_idx = torch.arange(total_samples, device=device).unsqueeze(0)
        return (
            (row_idx == col_idx)
            | (col_idx == pos_partner.unsqueeze(1))
            | (labels.unsqueeze(0) == labels.unsqueeze(1))
        )

    def compute_embeddings(self, query_toks1, query_toks2):
        """计算两个增强视图的嵌入"""
        outputs1 = self.encoder(**query_toks1, return_dict=True, output_hidden_states=False)
        outputs2 = self.encoder(**query_toks2, return_dict=True, output_hidden_states=False)
        last_hidden_state1 = outputs1.last_hidden_state
        last_hidden_state2 = outputs2.last_hidden_state

        if self.agg_mode == "cls":
            query_embed1 = last_hidden_state1[:, 0]
            query_embed2 = last_hidden_state2[:, 0]
        elif self.agg_mode == "mean":  # including padded tokens
            query_embed1 = last_hidden_state1.mean(1)
            query_embed2 = last_hidden_state2.mean(1)
        elif self.agg_mode == "mean_std":
            query_embed1 = (last_hidden_state1 * query_toks1['attention_mask'].unsqueeze(-1)).sum(1) / query_toks1[
                'attention_mask'].sum(-1).unsqueeze(-1)
            query_embed2 = (last_hidden_state2 * query_toks2['attention_mask'].unsqueeze(-1)).sum(1) / query_toks2[
                'attention_mask'].sum(-1).unsqueeze(-1)
        else:
            raise NotImplementedError()

        return query_embed1, query_embed2

    def compute_similarity_matrix(self, query_embed):
        """计算相似度矩阵"""
        embed_norm = F.normalize(query_embed, p=2, dim=1)
        sim_matrix = torch.mm(embed_norm, embed_norm.T)
        return sim_matrix

    def compute_contrastive_loss(self, embeddings, labels):
        """计算标准对比损失"""
        # 这里调用原有的loss函数
        return self.loss(embeddings, labels)  # 跳转到base_metric_loss_function中的forward

    def _uses_threshold_weighting(self):
        return self.loss_mode == 'threshold_weight'

    def _scheduled_hardness_threshold(self, progress):
        """预定义 hardness 阈值：按 epoch 进度或损失 EMA 线性调度。"""
        cfg = self.hardness_scheduler_cfg or {}
        start = float(cfg.get('start', 0.5))
        end = float(cfg.get('end', 0.8))
        mode = str(cfg.get('schedule', 'linear_progress'))
        if mode == 'linear_loss':
            # 损失从高→低时，阈值从 start→end（简单线性映射）
            loss_hi = float(cfg.get('loss_high', self._loss_ema_init))
            loss_lo = float(cfg.get('loss_low', 0.5))
            cur = float(self.loss_ema) if self.loss_ema is not None else loss_hi
            t = (loss_hi - cur) / max(loss_hi - loss_lo, 1e-6)
            t = float(min(1.0, max(0.0, t)))
        else:
            # 默认：随训练进度线性提升（epoch/step）
            t = float(min(1.0, max(0.0, progress)))
        return start + (end - start) * t

    def compute_hardness_threshold_infonce(self, embeddings, labels, threshold, temperature=None):
        """独立 Hardness Scheduler 损失（非 Mirror / 非 Bandit aux）。

        分母只保留 cos_sim > hardness_threshold 的有效负样本；
        若某 anchor 当前无硬负样本，则回退为全部有效负样本，避免空分母。
        """
        temperature = temperature if temperature is not None else self.infoNCE_tau
        batch_size = self.batch_size
        total_samples = 2 * batch_size
        device = embeddings.device
        threshold = float(threshold)

        if not torch.is_tensor(labels):
            labels = torch.as_tensor(labels, device=device)
        else:
            labels = labels.to(device)

        embeddings_norm = F.normalize(embeddings, p=2, dim=1)
        cos_sim = torch.mm(embeddings_norm, embeddings_norm.T)
        sim_matrix = cos_sim / temperature

        invalid_mask = self._build_invalid_negative_mask(labels, device)
        positive_mask = torch.zeros(total_samples, total_samples, dtype=torch.bool, device=device)
        for i in range(batch_size):
            positive_mask[i, i + batch_size] = True
            positive_mask[i + batch_size, i] = True

        self_mask = torch.eye(total_samples, dtype=torch.bool, device=device)
        valid_neg = (~invalid_mask) & (~positive_mask) & (~self_mask)
        hard_neg = valid_neg & (cos_sim > threshold)

        # 无硬负样本的行回退到全部有效负样本
        has_hard = hard_neg.any(dim=1, keepdim=True)
        neg_mask = torch.where(has_hard, hard_neg, valid_neg)

        pos_indices = torch.zeros(total_samples, dtype=torch.long, device=device)
        for i in range(total_samples):
            pos_indices[i] = i + batch_size if i < batch_size else i - batch_size

        pos_exp = torch.exp(sim_matrix[torch.arange(total_samples, device=device), pos_indices])
        neg_exp_sum = (torch.exp(sim_matrix) * neg_mask.float()).sum(dim=1)
        denominators = torch.clamp(pos_exp + neg_exp_sum, min=1e-8)
        losses = -torch.log(pos_exp / denominators)

        active = neg_exp_sum > 0
        if not torch.any(active):
            return embeddings.new_zeros(())
        return losses[active].mean()

    def compute_threshold_weighted_contrastive_loss(
        self, embeddings, labels, threshold, temperature=None,
    ):
        """难度感知 InfoNCE：保留全部负样本，按相似度相对阈值加权"""
        temperature = temperature if temperature is not None else self.infoNCE_tau
        batch_size = self.batch_size
        total_samples = 2 * batch_size
        device = embeddings.device

        hard_w = float(self.threshold_cfg.get('hard_weight', 2.0))
        easy_w = float(self.threshold_cfg.get('easy_weight', 0.2))
        smooth_weight = bool(self.threshold_cfg.get('smooth_weight', False))
        smooth_temp = float(self.threshold_cfg.get('smooth_temp', 0.05))
        weight_normalize = bool(self.threshold_cfg.get('weight_normalize', False))
        threshold = float(threshold)

        if not torch.is_tensor(labels):
            labels = torch.as_tensor(labels, device=device)
        else:
            labels = labels.to(device)

        embeddings_norm = F.normalize(embeddings, p=2, dim=1)
        cos_sim = torch.mm(embeddings_norm, embeddings_norm.T)
        sim_matrix = cos_sim / temperature

        invalid_mask = self._build_invalid_negative_mask(labels, device)
        positive_mask = torch.zeros(total_samples, total_samples, dtype=torch.bool, device=device)
        for i in range(batch_size):
            positive_mask[i, i + batch_size] = True
            positive_mask[i + batch_size, i] = True

        label_diff = labels.unsqueeze(0) != labels.unsqueeze(1)
        self_mask = torch.eye(total_samples, dtype=torch.bool, device=device)
        neg_mask = label_diff & ~positive_mask & ~self_mask & ~invalid_mask

        pos_indices = torch.zeros(total_samples, dtype=torch.long, device=device)
        for i in range(total_samples):
            pos_indices[i] = i + batch_size if i < batch_size else i - batch_size

        if smooth_weight:
            # 平滑单调权重：w = easy + (hard-easy)·sigmoid((sim-τ)/T)
            gate = torch.sigmoid((cos_sim - threshold) / max(smooth_temp, 1e-6))
            neg_weights = easy_w + (hard_w - easy_w) * gate
        else:
            neg_weights = torch.where(cos_sim > threshold, hard_w, easy_w)
        neg_weights = neg_weights * neg_mask.float()

        if weight_normalize:
            # 归一化：保持每行负样本权重总质量 = 有效负样本个数（只改分布形状，不改整体尺度）
            neg_count = neg_mask.float().sum(dim=1)
            weight_sum = neg_weights.sum(dim=1)
            scale = torch.where(
                weight_sum > 0,
                neg_count / torch.clamp(weight_sum, min=1e-8),
                torch.ones_like(weight_sum),
            )
            neg_weights = neg_weights * scale.unsqueeze(1)

        pos_exp = torch.exp(sim_matrix[torch.arange(total_samples, device=device), pos_indices])
        neg_exp_sum = (torch.exp(sim_matrix) * neg_weights).sum(dim=1)
        denominators = torch.clamp(pos_exp + neg_exp_sum, min=1e-8)
        losses = -torch.log(pos_exp / denominators)

        active = neg_exp_sum > 0
        if not torch.any(active):
            return embeddings.new_zeros(())
        return losses[active].mean()

    def _compute_weighted_loss_value(self, embeddings, labels, threshold, temperature=None):
        with torch.no_grad():
            return float(self.compute_threshold_weighted_contrastive_loss(
                embeddings, labels, threshold, temperature=temperature,
            ).item())

    def _get_threshold_aux_coef(self, training_progress):
        cfg = self.threshold_cfg
        aux_coef = float(cfg.get('aux_coef', 0.12))
        cur_start = float(cfg.get('curriculum_start', 0.10))
        cur_span = float(cfg.get('curriculum_span', 0.50))
        curriculum = min(1.0, max(0.0, (training_progress - cur_start) / max(cur_span, 1e-6)))
        return aux_coef * curriculum

    def _uses_threshold_blend(self):
        return self._uses_threshold_weighting() and self.threshold_cfg.get('mirror_blend', False)

    def filter_negatives_by_action(self, embeddings, labels, action_info, sim_matrix=None):
        """v9: 策略自适应 K + margin 带采样 + hard 多样性去重"""
        batch_size = self.batch_size
        total_samples = 2 * batch_size
        strategy = action_info.get('strategy', 'hard')
        device = sim_matrix.device
        mining_cfg = self.rl_config.get('mining', {})
        margin_floor = mining_cfg.get('margin_floor', 0.02)
        diversity_thresh = mining_cfg.get('diversity_thresh', 0.92)

        k_map = mining_cfg.get('k_per_strategy', {
            'easy': max(8, batch_size // 3),
            'medium': max(6, batch_size // 4),
            'hard': max(4, batch_size // 6),
        })
        k_per_anchor = min(
            k_map.get(strategy, action_info.get('k_per_anchor', 16)),
            action_info.get('k_per_anchor', 32),
        )

        if not torch.is_tensor(labels):
            labels = torch.as_tensor(labels, device=device)
        else:
            labels = labels.to(device)

        invalid_mask = self._build_invalid_negative_mask(labels, device)
        valid_count = int((~invalid_mask[0]).sum().item())
        k = min(k_per_anchor, valid_count)
        if k <= 0:
            return []

        pos_partner = torch.arange(total_samples, device=device)
        pos_partner[:batch_size] = torch.arange(batch_size, device=device) + batch_size
        pos_partner[batch_size:] = torch.arange(batch_size, device=device)
        pos_sims = sim_matrix[torch.arange(total_samples, device=device), pos_partner]

        anchors = torch.arange(total_samples, device=device).unsqueeze(1)
        masked_sim = sim_matrix.masked_fill(invalid_mask, float('-inf'))
        k_fetch = k if strategy != 'hard' else min(k * 3, valid_count)

        if strategy == 'hard' and mining_cfg.get('diversity_dedup', True):
            margin_mask = sim_matrix > (pos_sims.unsqueeze(1) - margin_floor)
            masked_sim = masked_sim.masked_fill(margin_mask, float('-inf'))
            _, topk_idx = masked_sim.topk(k_fetch, dim=1)
            topk_idx = self._diversify_topk_indices(
                embeddings, topk_idx, k, diversity_thresh=diversity_thresh,
            )
        elif strategy == 'hard':
            margin_mask = sim_matrix > (pos_sims.unsqueeze(1) - margin_floor)
            masked_sim = masked_sim.masked_fill(margin_mask, float('-inf'))
            _, topk_idx = masked_sim.topk(k, dim=1)
        elif strategy == 'easy':
            masked_sim = sim_matrix.masked_fill(invalid_mask, float('inf'))
            _, topk_idx = masked_sim.topk(k, dim=1, largest=False)
        else:
            neg_sims = masked_sim.float().clone()
            neg_sims[invalid_mask] = float('nan')
            q25 = torch.nanquantile(neg_sims, 0.35, dim=1, keepdim=True)
            q75 = torch.nanquantile(neg_sims, 0.75, dim=1, keepdim=True)
            band_mask = (sim_matrix < q25) | (sim_matrix > q75)
            band_sim = sim_matrix.masked_fill(invalid_mask | band_mask, float('-inf'))
            _, topk_idx = band_sim.topk(k, dim=1)

        anchors = anchors.expand(-1, topk_idx.shape[1])
        pair_i = torch.minimum(anchors, topk_idx)
        pair_j = torch.maximum(anchors, topk_idx)
        unique_pairs = torch.stack([pair_i.reshape(-1), pair_j.reshape(-1)], dim=1).unique(dim=0)
        return [tuple(map(int, row.tolist())) for row in unique_pairs]

    def _diversify_topk_indices(self, embeddings, topk_idx, k, diversity_thresh=0.92):
        """MMR 式去重：避免 hard 负样本 embedding 过于相似"""
        device = embeddings.device
        emb = F.normalize(embeddings.float(), p=2, dim=1)
        total_anchors = topk_idx.shape[0]
        diversified = torch.zeros(total_anchors, k, dtype=torch.long, device=device)

        for i in range(total_anchors):
            candidates = topk_idx[i]
            picked = []
            for cand in candidates:
                j = int(cand.item())
                if j < 0:
                    continue
                if not picked:
                    picked.append(j)
                else:
                    picked_t = torch.tensor(picked, device=device, dtype=torch.long)
                    max_sim = float((emb[j] @ emb[picked_t].T).max().item())
                    if max_sim < diversity_thresh:
                        picked.append(j)
                if len(picked) >= k:
                    break
            if len(picked) < k:
                for cand in candidates:
                    j = int(cand.item())
                    if j not in picked:
                        picked.append(j)
                    if len(picked) >= k:
                        break
            fill_len = min(k, len(picked))
            if fill_len > 0:
                diversified[i, :fill_len] = torch.tensor(picked[:fill_len], device=device)
                if fill_len < k:
                    diversified[i, fill_len:] = diversified[i, fill_len - 1]
        return diversified

    def _build_selection_mask(self, selected_negatives, total_samples, device):
        selection_mask = torch.zeros(total_samples, total_samples, dtype=torch.bool, device=device)
        if not selected_negatives:
            return selection_mask
        pairs = torch.tensor(selected_negatives, device=device, dtype=torch.long)
        selection_mask[pairs[:, 0], pairs[:, 1]] = True
        selection_mask[pairs[:, 1], pairs[:, 0]] = True
        return selection_mask

    def _compute_selective_infonce(self, embeddings, labels, selected_negatives, temperature=0.04,
                                   strategy='hard'):
        """v8: margin 加权的 selective InfoNCE"""
        batch_size = self.batch_size
        total_samples = 2 * batch_size
        device = embeddings.device
        if labels.device != device:
            labels = labels.to(device)

        embeddings_norm = F.normalize(embeddings, p=2, dim=1)
        cos_sim = torch.mm(embeddings_norm, embeddings_norm.T)
        sim_matrix = cos_sim / temperature
        selection_mask = self._build_selection_mask(selected_negatives, total_samples, device)

        positive_mask = torch.zeros(total_samples, total_samples, dtype=torch.bool, device=device)
        for i in range(batch_size):
            positive_mask[i, i + batch_size] = True
            positive_mask[i + batch_size, i] = True

        pos_indices = torch.zeros(total_samples, dtype=torch.long, device=device)
        for i in range(total_samples):
            pos_indices[i] = i + batch_size if i < batch_size else i - batch_size

        pos_sims = sim_matrix[torch.arange(total_samples, device=device), pos_indices]

        labels_expanded = labels.unsqueeze(0)
        label_diff_mask = labels_expanded != labels_expanded.T
        self_mask = torch.eye(total_samples, dtype=torch.bool, device=device)
        negative_mask = selection_mask & ~positive_mask & label_diff_mask & ~self_mask

        exp_sim_matrix = torch.exp(sim_matrix)
        raw_neg = exp_sim_matrix * negative_mask.float()

        if strategy == 'hard':
            hardness = torch.clamp(sim_matrix, min=0.0) * negative_mask.float()
            weights = hardness / hardness.sum(dim=1, keepdim=True).clamp(min=1e-8)
            neg_sums = (raw_neg * weights).sum(dim=1)
        elif strategy == 'easy':
            easiness = (1.0 - torch.clamp(sim_matrix, min=0.0)) * negative_mask.float()
            weights = easiness / easiness.sum(dim=1, keepdim=True).clamp(min=1e-8)
            neg_sums = (raw_neg * weights).sum(dim=1)
        else:
            neg_sums = raw_neg.sum(dim=1)

        active = neg_sums > 0
        if not torch.any(active):
            return embeddings.new_zeros(())

        pos_exp = torch.exp(pos_sims[active])
        denominators = torch.clamp(pos_exp + neg_sums[active], min=1e-8)
        losses = -torch.log(pos_exp / denominators)
        return losses.mean()

    def _update_loss_tracking(self, full_loss_val):
        loss_val = float(full_loss_val)
        if self.loss_ema is None:
            self.loss_ema = loss_val
            self.loss_delta_ema = 0.0
        else:
            delta = self.loss_ema - loss_val
            self.loss_delta_ema = (
                self._loss_ema_beta * self.loss_delta_ema + (1 - self._loss_ema_beta) * delta
            )
            self.loss_ema = self._loss_ema_beta * self.loss_ema + (1 - self._loss_ema_beta) * loss_val

    def _get_adaptive_aux_coef(self, strategy, state_vector, training_progress):
        if self.rl_version in ('v7', 'v7x', 'v7xl', 'v7p', 'v7e'):
            aux_weights = self.rl_config.get('aux_weights', {
                'easy': 0.0, 'medium': 0.08, 'hard': 0.12,
            })
            base = float(aux_weights.get(strategy, 0.0))
            if base <= 0:
                return 0.0
            state = self.state_extractor.metrics_from_state(state_vector)
            cur_cfg = self.rl_config.get('curriculum', {})
            cur_start = float(cur_cfg.get('start', 0.05))
            cur_span = float(cur_cfg.get('span', 0.45))
            curriculum = min(1.0, max(0.0, (training_progress - cur_start) / max(cur_span, 1e-6)))
            if curriculum <= 0 or (state['collapse_risk'] > 0.65 and self.rl_version not in ('v7x', 'v7xl', 'v7p', 'v7e')):
                return 0.0
            margin = state['margin']
            hard_ratio = state['hard_ratio']
            if strategy == 'hard':
                scale = 1.0 + max(0.0, hard_ratio - 0.25) * 1.5 + max(0.0, 0.35 - margin) * 1.0
                if self.rl_version in ('v7x', 'v7xl', 'v7p', 'v7e'):
                    scale *= 1.25
            elif strategy == 'medium':
                scale = 1.0 + max(0.0, 0.30 - abs(margin - 0.25)) * 1.2
                if self.rl_version in ('v7x', 'v7xl', 'v7p', 'v7e'):
                    scale *= 1.15
            else:
                scale = 1.0
            if self.total_epochs > 1 and training_progress > 1.0 / self.total_epochs:
                scale *= float(self.rl_config.get('late_epoch_aux_boost', 1.0))
            return base * curriculum * scale

        aux_weights = self.rl_config.get('aux_weights', {
            'easy': 0.04,
            'medium': 0.10,
            'hard': 0.14,
        })
        base = float(aux_weights.get(strategy, 0.0))
        if base <= 0:
            return 0.0

        state = self.state_extractor.metrics_from_state(state_vector)
        curriculum = min(1.0, max(0.0, (training_progress - 0.10) / 0.70))
        if curriculum <= 0:
            return 0.0

        if state['collapse_risk'] > 0.65 and strategy != 'easy':
            return 0.0
        if state['false_hard_ratio'] > 0.35 and strategy == 'hard':
            base *= 0.5

        margin = state['margin']
        hard_ratio = state['hard_ratio']
        selective_potential = state.get('selective_potential', 0.2)
        scale = 1.0 + 0.5 * selective_potential

        if strategy == 'hard':
            scale *= 1.0 + max(0.0, hard_ratio - 0.25) * 1.2 + max(0.0, 0.30 - margin) * 0.8
        elif strategy == 'medium':
            scale *= 1.0 + max(0.0, state.get('medium_band_ratio', 0.3) - 0.20) * 1.0
        else:
            scale *= 1.0 + max(0.0, state['collapse_risk'] - 0.45) * 1.5

        return base * curriculum * scale

    def _align_selective_coef(self, embeddings, full_loss, selective_loss, aux_coef, strategy='hard'):
        """梯度范数对齐：限制 L_selective 对 encoder 的梯度不超过 L_full 的一定比例"""
        align_cfg = self.rl_config.get('grad_align', {})
        if not align_cfg.get('enabled', True) or aux_coef <= 0:
            return aux_coef
        if strategy == 'easy':
            return aux_coef
        if selective_loss.detach() <= 1e-8:
            return aux_coef

        target_ratio = float(align_cfg.get('target_ratio', 0.55))
        loss_ratio = float(
            (full_loss.detach() / selective_loss.detach().clamp(min=1e-8)).clamp(0.2, 3.0).item()
        )
        scale = min(1.0, target_ratio * loss_ratio)
        scale = max(scale, float(align_cfg.get('min_scale', 0.40)))

        if embeddings.requires_grad:
            try:
                g_full = torch.autograd.grad(
                    full_loss, embeddings, retain_graph=True, allow_unused=True,
                )[0]
                g_sel = torch.autograd.grad(
                    selective_loss, embeddings, retain_graph=True, allow_unused=True,
                )[0]
                if g_full is not None and g_sel is not None:
                    norm_full = float(g_full.norm().item())
                    norm_sel = float(g_sel.norm().item())
                    if norm_sel >= 1e-8:
                        grad_scale = min(1.0, target_ratio * norm_full / norm_sel)
                        grad_scale = max(grad_scale, float(align_cfg.get('min_scale', 0.40)))
                        scale = 0.5 * scale + 0.5 * grad_scale
            except RuntimeError:
                pass

        ema_beta = float(align_cfg.get('ema_beta', 0.80))
        self._grad_align_ema = ema_beta * self._grad_align_ema + (1.0 - ema_beta) * scale
        return aux_coef * self._grad_align_ema

    def compute_contrastive_loss_with_selection(self, embeddings, labels, selected_negatives,
                                                temperature=0.04, strategy='hard',
                                                training_progress=1.0, state_vector=None):
        """Mirror 全量 InfoNCE + 梯度对齐的辅助 selective loss"""
        full_loss = self.compute_contrastive_loss(embeddings, labels)

        if state_vector is None:
            aux_coef = 0.0
        else:
            aux_coef = self._get_adaptive_aux_coef(strategy, state_vector, training_progress)
        if aux_coef <= 0:
            return full_loss

        selective_loss = self._compute_selective_infonce(
            embeddings, labels, selected_negatives, temperature=temperature, strategy=strategy
        )
        if selective_loss.detach() <= 1e-8:
            return full_loss

        aux_coef = self._align_selective_coef(
            embeddings, full_loss, selective_loss, aux_coef, strategy=strategy,
        )
        return full_loss + aux_coef * selective_loss

    def _compute_selective_loss_value(self, embeddings, labels, selected_negatives, strategy='hard'):
        if not selected_negatives:
            return 0.0
        with torch.no_grad():
            return float(self._compute_selective_infonce(
                embeddings, labels, selected_negatives,
                temperature=self.infoNCE_tau, strategy=strategy,
            ).item())

    def _update_sts_margin_ema(self, margin):
        margin = float(margin)
        if self.sts_margin_ema is None:
            self.sts_margin_ema = margin
        else:
            self.sts_margin_ema = (
                self._sts_margin_beta * self.sts_margin_ema
                + (1.0 - self._sts_margin_beta) * margin
            )

    def _sts_proxy_reward(self, old_m, new_m):
        """STS proxy: margin 超越 EMA 目标的改进 + 绝对超越奖励"""
        if self.sts_margin_ema is None:
            return 0.0
        target = self.sts_margin_ema
        old_gap = old_m['margin'] - target
        new_gap = new_m['margin'] - target
        improve = float(np.tanh((new_gap - old_gap) * 18.0) * 3.5)
        beat_bonus = float(np.tanh(new_gap * 12.0) * 1.5) if new_gap > 0 else 0.0
        return improve + beat_bonus

    def _update_reward_tracking(self, reward):
        reward = float(reward)
        self.reward_ema = (
            self._reward_ema_beta * self.reward_ema + (1 - self._reward_ema_beta) * reward
        )

    def compute_reward(self, old_state, new_state, pre_full_loss=None, post_full_loss=None,
                       strategy=None, pre_selective_loss=0.0, post_selective_loss=0.0,
                       old_pair_stats=None, new_pair_stats=None, threshold=None,
                       pre_sim_matrix=None, post_sim_matrix=None, labels=None):
        if self._uses_threshold_weighting():
            return self._compute_reward_threshold(
                old_state, new_state,
                pre_weighted_loss=pre_selective_loss,
                post_weighted_loss=post_selective_loss,
                threshold=threshold,
                pre_full_loss=pre_full_loss,
                post_full_loss=post_full_loss,
                pre_sim_matrix=pre_sim_matrix,
                post_sim_matrix=post_sim_matrix,
                labels=labels,
            )
        if self.rl_version in ('v7', 'v7x', 'v7xl', 'v7p', 'v7e'):
            sts_cfg = self.rl_config.get('sts_reward', {})
            if sts_cfg.get('enabled', False) or self.rl_version in ('v7x', 'v7xl', 'v7p', 'v7e'):
                return self._compute_reward_v7_sts(
                    old_state, new_state, pre_full_loss, post_full_loss, strategy,
                    pre_selective_loss, post_selective_loss, old_pair_stats, new_pair_stats,
                )
            return self._compute_reward_v7(
                old_state, new_state, pre_full_loss, post_full_loss, strategy,
                pre_selective_loss, post_selective_loss, old_pair_stats, new_pair_stats,
            )
        return self._compute_reward_v9(
            old_state, new_state, pre_full_loss, post_full_loss, strategy,
            pre_selective_loss, post_selective_loss, old_pair_stats, new_pair_stats,
        )

    def _hard_easy_kl_score(self, sim_matrix, labels, threshold):
        """硬/易负样本相似度直方图的 KL 对称散度（越大说明阈值切分越清晰）"""
        if sim_matrix is None or threshold is None:
            return 0.0
        device = sim_matrix.device
        if not torch.is_tensor(labels):
            labels = torch.as_tensor(labels, device=device)
        else:
            labels = labels.to(device)

        invalid = self._build_invalid_negative_mask(labels, device)
        neg_sims = sim_matrix.masked_fill(invalid, float('nan')).reshape(-1)
        valid = neg_sims[~torch.isnan(neg_sims)]
        if int(valid.numel()) < 16:
            return 0.0

        thr = float(threshold)
        hard = valid[valid > thr]
        easy = valid[valid <= thr]
        if int(hard.numel()) < 4 or int(easy.numel()) < 4:
            return 0.0

        icfg = self.rl_config.get('intrinsic_reward', {})
        bins = int(icfg.get('hist_bins', 10))
        hard_hist = torch.histc(hard.float().cpu(), bins=bins, min=0.0, max=1.0) + 1e-4
        easy_hist = torch.histc(easy.float().cpu(), bins=bins, min=0.0, max=1.0) + 1e-4
        p_h = hard_hist / hard_hist.sum()
        p_e = easy_hist / easy_hist.sum()
        kl_he = float((p_h * (p_h / p_e).log()).sum().item())
        kl_eh = float((p_e * (p_e / p_h).log()).sum().item())
        return max(0.0, 0.5 * (kl_he + kl_eh))

    def _compute_reward_threshold(self, old_state, new_state,
                                  pre_weighted_loss=None, post_weighted_loss=None,
                                  threshold=None, pre_full_loss=None, post_full_loss=None,
                                  pre_sim_matrix=None, post_sim_matrix=None, labels=None):
        """连续阈值 bandit 奖励：外部 r_pos/r_neg + 损失改进 + 可选 KL 内在奖励"""
        old_m = self.state_extractor.metrics_from_state(old_state)
        new_m = self.state_extractor.metrics_from_state(new_state)
        icfg = self.rl_config.get('intrinsic_reward', {})
        use_intrinsic = bool(icfg.get('enabled', False))

        r_pos = float(np.tanh((new_m['pos_mean'] - old_m['pos_mean']) * 12.0) * 3.0)
        r_neg = float(np.tanh((old_m['neg_mean'] - new_m['neg_mean']) * 12.0) * 3.0)

        margin_delta = new_m['margin'] - old_m['margin']
        core_reward = float(np.tanh(margin_delta * 15.0) * 5.0)

        weighted_improve = 0.0
        if pre_weighted_loss is not None and post_weighted_loss is not None:
            weighted_improve = float(
                np.tanh((float(pre_weighted_loss) - float(post_weighted_loss)) * 12) * 3.0
            )

        full_improve = 0.0
        if pre_full_loss is not None and post_full_loss is not None:
            full_improve = float(
                np.tanh((float(pre_full_loss) - float(post_full_loss)) * 12) * 3.0
            )

        if self._uses_threshold_blend():
            loss_improve = 0.55 * full_improve + 0.45 * weighted_improve
        else:
            loss_improve = weighted_improve

        phi_old = old_m['pos_mean'] - old_m['neg_p90']
        phi_new = new_m['pos_mean'] - new_m['neg_p90']
        shaping = float(np.tanh((phi_new - phi_old) * 10) * 1.5)
        collapse_penalty = -0.8 if new_m['collapse_risk'] > 0.72 else 0.0

        intrinsic_reward = 0.0
        if use_intrinsic and labels is not None:
            kl_pre = self._hard_easy_kl_score(pre_sim_matrix, labels, threshold)
            kl_post = self._hard_easy_kl_score(post_sim_matrix, labels, threshold)
            kl_scale = float(icfg.get('kl_scale', 2.5))
            sep_bonus = float(np.tanh(kl_post * kl_scale) * float(icfg.get('sep_bonus', 2.0)))
            delta_bonus = float(
                np.tanh((kl_post - kl_pre) * kl_scale) * float(icfg.get('delta_bonus', 1.5))
            )
            intrinsic_reward = (
                float(icfg.get('sep_weight', 0.55)) * sep_bonus +
                float(icfg.get('delta_weight', 0.45)) * delta_bonus
            )

        if use_intrinsic:
            w = icfg.get('mix_weights', {})
            total_reward = (
                float(w.get('r_pos', 0.22)) * r_pos +
                float(w.get('r_neg', 0.18)) * r_neg +
                float(w.get('loss', 0.22)) * loss_improve +
                float(w.get('margin', 0.10)) * core_reward +
                float(w.get('intrinsic', 0.20)) * intrinsic_reward +
                float(w.get('shaping', 0.08)) * shaping +
                collapse_penalty
            )
        else:
            total_reward = 0.40 * core_reward + 0.45 * loss_improve + 0.15 * shaping + collapse_penalty

        return float(np.clip(total_reward, -10.0, 10.0))

    def _compute_reward_v7_sts(self, old_state, new_state, pre_full_loss=None, post_full_loss=None,
                               strategy=None, pre_selective_loss=0.0, post_selective_loss=0.0,
                               old_pair_stats=None, new_pair_stats=None):
        """v7 + STS 对齐：margin 为核心，STS proxy 引导 bandit"""
        old_m = self.state_extractor.metrics_from_state(old_state)
        new_m = self.state_extractor.metrics_from_state(new_state)
        old_pair_stats = old_pair_stats or {}
        new_pair_stats = new_pair_stats or {}
        w = self.rl_config.get('sts_reward', {})

        margin_delta = new_m['margin'] - old_m['margin']
        core_reward = float(np.tanh(margin_delta * 15.0) * 5.0)

        pos_delta = new_m['pos_mean'] - old_m['pos_mean']
        hard_tail_delta = old_m['neg_p90'] - new_m['neg_p90']
        sel_delta = float(pre_selective_loss) - float(post_selective_loss)
        diversity_delta = new_m['diversity'] - old_m['diversity']
        hardest_pair_delta = float(old_pair_stats.get('hardest_sim', old_m['neg_p90'])) - float(
            new_pair_stats.get('hardest_sim', new_m['neg_p90'])
        )

        if strategy == 'easy':
            strategy_reward = (
                float(np.tanh(pos_delta * 12) * 2.5) +
                float(np.tanh(diversity_delta * 10) * 2.0)
            )
            if old_m['collapse_risk'] > 0.50:
                strategy_reward += 0.8
        elif strategy == 'medium':
            strategy_reward = (
                float(np.tanh(margin_delta * 12) * 3.0) +
                float(np.tanh(hardest_pair_delta * 12) * 2.0)
            )
        elif strategy == 'hard':
            strategy_reward = (
                float(np.tanh(hard_tail_delta * 12) * 2.5) +
                float(np.tanh(sel_delta * 10) * 2.5) +
                float(np.tanh(hardest_pair_delta * 14) * 2.0)
            )
        else:
            strategy_reward = 0.0

        sts_proxy = self._sts_proxy_reward(old_m, new_m)
        self._update_sts_margin_ema(new_m['margin'])

        loss_improve = 0.0
        if pre_full_loss is not None and post_full_loss is not None:
            loss_improve = float(np.tanh((float(pre_full_loss) - float(post_full_loss)) * 12) * 2.0)

        phi_old = old_m['pos_mean'] - old_m['neg_p90']
        phi_new = new_m['pos_mean'] - new_m['neg_p90']
        shaping = float(np.tanh((phi_new - phi_old) * 10) * 1.5)

        mismatch_penalty = 0.0
        if strategy == 'hard' and old_m['hard_ratio'] < 0.15:
            mismatch_penalty = -1.0
        elif strategy == 'easy' and old_m['hard_ratio'] > 0.45:
            mismatch_penalty = -0.6
        collapse_penalty = -0.8 if new_m['collapse_risk'] > 0.72 else 0.0

        total_reward = (
            float(w.get('core_margin_weight', 0.40)) * core_reward +
            float(w.get('sts_proxy_weight', 0.25)) * sts_proxy +
            float(w.get('strategy_weight', 0.25)) * strategy_reward +
            float(w.get('loss_weight', 0.05)) * loss_improve +
            float(w.get('shaping_weight', 0.05)) * shaping +
            mismatch_penalty +
            collapse_penalty
        )
        return float(np.clip(total_reward, -10.0, 10.0))

    def _compute_reward_v7(self, old_state, new_state, pre_full_loss=None, post_full_loss=None,
                           strategy=None, pre_selective_loss=0.0, post_selective_loss=0.0,
                           old_pair_stats=None, new_pair_stats=None):
        """v7 bandit reward"""
        old_m = self.state_extractor.metrics_from_state(old_state)
        new_m = self.state_extractor.metrics_from_state(new_state)
        old_pair_stats = old_pair_stats or {}
        new_pair_stats = new_pair_stats or {}

        base_reward = 0.0
        if pre_full_loss is not None and post_full_loss is not None:
            base_reward = float(np.tanh((float(pre_full_loss) - float(post_full_loss)) * 12) * 4.0)

        margin_delta = new_m['margin'] - old_m['margin']
        pos_delta = new_m['pos_mean'] - old_m['pos_mean']
        hard_tail_delta = old_m['neg_p90'] - new_m['neg_p90']
        sel_delta = float(pre_selective_loss) - float(post_selective_loss)
        diversity_delta = new_m['diversity'] - old_m['diversity']
        hardest_pair_delta = float(old_pair_stats.get('hardest_sim', old_m['neg_p90'])) - float(
            new_pair_stats.get('hardest_sim', new_m['neg_p90'])
        )

        if strategy == 'easy':
            action_reward = float(np.tanh(pos_delta * 12) * 3.0) + float(np.tanh(diversity_delta * 8) * 2.0)
        elif strategy == 'medium':
            action_reward = float(np.tanh(margin_delta * 12) * 3.5) + float(np.tanh(hardest_pair_delta * 10) * 2.0)
        elif strategy == 'hard':
            action_reward = (
                float(np.tanh(hard_tail_delta * 12) * 3.0) +
                float(np.tanh(hardest_pair_delta * 14) * 3.5) +
                float(np.tanh(sel_delta * 8) * 1.5)
            )
        else:
            action_reward = 0.0

        phi_old = old_m['pos_mean'] - old_m['neg_p90']
        phi_new = new_m['pos_mean'] - new_m['neg_p90']
        shaping = float(np.tanh((phi_new - phi_old) * 10) * 2.0)
        mismatch_penalty = 0.0
        if strategy == 'hard' and old_m['hard_ratio'] < 0.15:
            mismatch_penalty = -1.0
        elif strategy == 'easy' and old_m['hard_ratio'] > 0.45:
            mismatch_penalty = -0.6

        total_reward = (
            0.30 * base_reward + 0.50 * action_reward + 0.15 * shaping +
            0.05 * float(np.tanh(hardest_pair_delta * 10) * 2.0) + mismatch_penalty
        )
        return float(np.clip(total_reward, -10.0, 10.0))

    def _compute_reward_v9(self, old_state, new_state, pre_full_loss=None, post_full_loss=None,
                           strategy=None, pre_selective_loss=0.0, post_selective_loss=0.0,
                           old_pair_stats=None, new_pair_stats=None):
        """v8: margin 对齐主奖励 + 策略专属项 + 去冗余"""
        old_m = self.state_extractor.metrics_from_state(old_state)
        new_m = self.state_extractor.metrics_from_state(new_state)
        old_pair_stats = old_pair_stats or {}
        new_pair_stats = new_pair_stats or {}

        margin_delta = new_m['margin'] - old_m['margin']
        core_reward = float(np.tanh(margin_delta * 15.0) * 5.0)

        pos_delta = new_m['pos_mean'] - old_m['pos_mean']
        diversity_delta = new_m['diversity'] - old_m['diversity']
        hard_tail_delta = old_m['neg_p90'] - new_m['neg_p90']
        sel_delta = float(pre_selective_loss) - float(post_selective_loss)
        hardest_pair_delta = float(old_pair_stats.get('hardest_sim', old_m['neg_p90'])) - float(
            new_pair_stats.get('hardest_sim', new_m['neg_p90'])
        )
        false_hard_delta = old_m.get('false_hard_ratio', 0.0) - new_m.get('false_hard_ratio', 0.0)

        if strategy == 'easy':
            strategy_reward = (
                float(np.tanh(pos_delta * 12) * 2.5) +
                float(np.tanh(diversity_delta * 10) * 2.5)
            )
            if old_m['collapse_risk'] > 0.50:
                strategy_reward += 1.0
        elif strategy == 'medium':
            strategy_reward = (
                float(np.tanh(margin_delta * 12) * 3.0) +
                float(np.tanh(hardest_pair_delta * 12) * 2.0)
            )
        elif strategy == 'hard':
            strategy_reward = (
                float(np.tanh(hard_tail_delta * 12) * 2.5) +
                float(np.tanh(sel_delta * 10) * 2.5) +
                float(np.tanh(false_hard_delta * 15) * 1.5)
            )
        else:
            strategy_reward = 0.0

        loss_improve = 0.0
        if pre_full_loss is not None and post_full_loss is not None:
            loss_improve = float(np.tanh((float(pre_full_loss) - float(post_full_loss)) * 12) * 2.0)

        phi_old = old_m['pos_mean'] - old_m['neg_p90']
        phi_new = new_m['pos_mean'] - new_m['neg_p90']
        shaping = float(np.tanh((phi_new - phi_old) * 10) * 1.5)

        mismatch_penalty = 0.0
        if strategy == 'hard' and old_m['hard_ratio'] < 0.15:
            mismatch_penalty = -1.2
        elif strategy == 'hard' and old_m.get('false_hard_ratio', 0.0) > 0.40:
            mismatch_penalty = -0.8
        elif strategy == 'easy' and old_m['hard_ratio'] > 0.45:
            mismatch_penalty = -0.6

        collapse_penalty = -1.0 if new_m['collapse_risk'] > 0.72 else 0.0
        sts_proxy = self._sts_proxy_reward(old_m, new_m)
        self._update_sts_margin_ema(new_m['margin'])

        total_reward = (
            0.45 * core_reward +
            0.28 * strategy_reward +
            0.15 * sts_proxy +
            0.07 * loss_improve +
            0.05 * shaping +
            mismatch_penalty +
            collapse_penalty
        )
        return float(np.clip(total_reward, -10.0, 10.0))

    ## 多维状态向量的reward
    def compute_reward1(self, old_state, new_state):
        """计算RL奖励"""
        # 使用StateExtractor提取摘要特征进行比较
        old_pos_mean, old_neg_mean = self.state_extractor._extract_similarity_stats(old_state)
        new_pos_mean, new_neg_mean = self.state_extractor._extract_similarity_stats(new_state)

        # 1. 正样本对相似度均值增加奖励（最重要）
        pos_improvement = new_pos_mean - old_pos_mean
        # 使用非线性变换
        pos_reward = np.tanh(pos_improvement * 10) * 5.0  # 限制在[-5, 5]

        # 2. 负样本对相似度均值降低奖励
        # 负样本对相似度应该降低，表示负样本更不相似
        neg_improvement = old_neg_mean - new_neg_mean  # 负的改进（降低是好的）
        neg_reward = np.tanh(neg_improvement * 10) * 3.0  # 限制在[-3, 3]

        # 添加边界奖励（避免极端值）
        # 如果正样本相似度过高（>0.95）或负样本相似度过低（<0.05），给予小惩罚
        if new_pos_mean > 0.95:
            pos_reward -= 0.1
        if new_neg_mean < 0.05:
            neg_reward -= 0.1

        # 加权组合
        weights = {
            'pos': 1.5,  # 正样本改进最重要
            'neg': 1.2  # 负样本改进次重要
        }
        # 总奖励 = 正样本改进 + 负样本改进
        total_reward = (
                weights['pos'] * pos_reward +
                weights['neg'] * neg_reward
        )

        # 添加边界奖励（避免极端值）
        # 如果正样本相似度过高（>0.95）或负样本相似度过低（<0.05），给予小惩罚
        if new_pos_mean > 0.95:
            total_reward -= 0.1
        if new_neg_mean < 0.05:
            total_reward -= 0.1

        # 奖励裁剪
        # total_reward = np.clip(total_reward, -1.0, 1.0)
        return total_reward

    def _extract_rl_state(self, query_embed, labels, sim_matrix, progress):
        return self.state_extractor.extract_state(
            embeddings=query_embed.detach(),
                    labels=labels,
            sim_matrix=sim_matrix.detach(),
                    current_step=self.global_step,
            training_progress=progress,
            loss_ema=self.loss_ema,
            loss_delta_ema=self.loss_delta_ema,
            reward_ema=self.reward_ema,
            bandit_posterior=self.action_selector.get_bandit_posterior(),
            sts_margin_ema=self.sts_margin_ema,
        )

    def _run_rl_action_selection(self, query_embed, labels, sim_matrix, progress):
        self.action_selector.update_training_stage(progress)
        with torch.no_grad():
            old_state = self._extract_rl_state(query_embed, labels, sim_matrix, progress)
            action, strategy, action_info = self.action_selector.select_action(state_vector=old_state)
            selected_negatives = None
            old_pair_stats = {}
            pre_aux_loss = 0.0
            if self._uses_threshold_weighting():
                threshold = float(action_info['threshold'])
                pre_aux_loss = self._compute_weighted_loss_value(
                    query_embed.detach(), labels, threshold,
                )
            else:
                selected_negatives = self.filter_negatives_by_action(
                    embeddings=query_embed.detach(),
                    labels=labels,
                    action_info=action_info,
                    sim_matrix=sim_matrix.detach(),
                )
                old_pair_stats = dict(self.state_extractor.last_pair_stats)
                pre_aux_loss = self._compute_selective_loss_value(
                    query_embed.detach(), labels, selected_negatives,
                    strategy=action_info.get('strategy', 'hard'),
                )
        return old_state, action, strategy, action_info, selected_negatives, pre_aux_loss, old_pair_stats

    def _compute_training_loss(self, query_embed, labels, action_info, old_state,
                               selected_negatives, progress, rl_affects_loss):
        if self.use_rl and rl_affects_loss and action_info is not None:
            if self._uses_threshold_weighting():
                threshold = action_info['threshold']
                if self._uses_threshold_blend():
                    full_loss = self.compute_contrastive_loss(query_embed, labels)
                    aux_coef = self._get_threshold_aux_coef(progress)
                    if aux_coef <= 0:
                        return full_loss
                    weighted_loss = self.compute_threshold_weighted_contrastive_loss(
                        query_embed, labels, threshold,
                    )
                    return full_loss + aux_coef * weighted_loss
                return self.compute_threshold_weighted_contrastive_loss(
                    query_embed, labels, threshold,
                )
            if selected_negatives is not None:
                return self.compute_contrastive_loss_with_selection(
                    embeddings=query_embed,
                    labels=labels,
                    selected_negatives=selected_negatives,
                    temperature=self.infoNCE_tau,
                    strategy=action_info.get('strategy', 'hard'),
                    training_progress=progress,
                    state_vector=old_state,
                )
        return self.compute_contrastive_loss(query_embed, labels)

    def train_step(self, args, query_toks1, query_toks2, optimizer, current_epoch, total_epochs,
                   scaler, step_in_epoch=0, steps_per_epoch=1):
        """带RL的对比学习训练步骤（RL 模式下 2 次 encoder 前向）"""
        self.current_epoch = current_epoch
        self.total_epochs = total_epochs
        progress = (
            (current_epoch - 1) + (step_in_epoch + 1) / max(steps_per_epoch, 1)
        ) / max(total_epochs, 1)
        progress = float(min(1.0, max(0.0, progress)))
        device = query_toks1['input_ids'].device
        labels = self._get_batch_labels(device)

        action = None
        action_info = None
        selected_negatives = None
        old_state = None
        reward = 0
        pre_selective_loss = 0.0
        old_pair_stats = {}

        # ========== 1. 前向 + loss（AMP 与 train.py 对齐） ==========
        if args.amp:
            with autocast():
                query_embed1, query_embed2 = self.compute_embeddings(query_toks1, query_toks2)
                query_embed = torch.cat([query_embed1, query_embed2], dim=0)
                sim_matrix = self.compute_similarity_matrix(query_embed)

                if self.use_hardness_scheduler:
                    threshold = self._scheduled_hardness_threshold(progress)
                    action_info = {
                        'strategy': 'threshold',
                        'threshold': threshold,
                        'action_type': 'scheduled',
                    }
                    loss = self.compute_hardness_threshold_infonce(
                        query_embed, labels, threshold,
                    )
                elif self.use_rl:
                    (old_state, action, strategy, action_info,
                     selected_negatives, pre_selective_loss, old_pair_stats) = (
                        self._run_rl_action_selection(query_embed, labels, sim_matrix, progress)
                    )
                    loss = self._compute_training_loss(
                        query_embed, labels, action_info, old_state,
                        selected_negatives, progress, args.rl_affect_loss,
                    )
                else:
                    loss = self.compute_contrastive_loss(query_embed, labels)
        else:
            query_embed1, query_embed2 = self.compute_embeddings(query_toks1, query_toks2)
            query_embed = torch.cat([query_embed1, query_embed2], dim=0)
            sim_matrix = self.compute_similarity_matrix(query_embed)

            if self.use_hardness_scheduler:
                threshold = self._scheduled_hardness_threshold(progress)
                action_info = {
                    'strategy': 'threshold',
                    'threshold': threshold,
                    'action_type': 'scheduled',
                }
                loss = self.compute_hardness_threshold_infonce(
                    query_embed, labels, threshold,
                )
            elif self.use_rl:
                (old_state, action, strategy, action_info,
                 selected_negatives, pre_selective_loss, old_pair_stats) = (
                    self._run_rl_action_selection(query_embed, labels, sim_matrix, progress)
                )
                loss = self._compute_training_loss(
                    query_embed, labels, action_info, old_state,
                    selected_negatives, progress, args.rl_affect_loss,
                )
            else:
                loss = self.compute_contrastive_loss(query_embed, labels)

        # ========== 2. 反向传播和更新编码器 ==========
        if args.amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        # 强基线：无 RL Agent，不做二次前向 / reward / 策略更新
        if self.use_hardness_scheduler:
            self._update_loss_tracking(float(loss.detach().item()))
            if action_info is not None:
                self.threshold_history.append(float(action_info['threshold']))
            self.training_history.append({
                'step': self.global_step,
                'epoch': current_epoch,
                'action': None,
                'action_info': action_info,
                'reward': 0,
                'loss': loss.item(),
            })
            self.loss_history.append(loss.item())
            self.global_step += 1
            return loss.item(), 0, action_info

        # ========== 4. RL 奖励与策略更新（step 后重新前向，同 batch） ==========
        if self.use_rl:
            with torch.no_grad():
                if self._uses_threshold_weighting() and action_info is not None:
                    threshold = float(action_info['threshold'])
                    pre_selective_loss = self._compute_weighted_loss_value(
                        query_embed.detach(), labels, threshold,
                    )
                    new_embed1, new_embed2 = self.compute_embeddings(query_toks1, query_toks2)
                    new_embed = torch.cat([new_embed1, new_embed2], dim=0)
                    new_sim_matrix = self.compute_similarity_matrix(new_embed)
                    post_selective_loss = self._compute_weighted_loss_value(
                        new_embed, labels, threshold,
                    )
                    if self._uses_threshold_blend():
                        pre_full_loss = self.compute_contrastive_loss(query_embed.detach(), labels)
                        post_full_loss = self.compute_contrastive_loss(new_embed, labels)
                    else:
                        pre_full_loss = pre_selective_loss
                        post_full_loss = post_selective_loss
                else:
                    pre_full_loss = self.compute_contrastive_loss(query_embed.detach(), labels)
                    new_embed1, new_embed2 = self.compute_embeddings(query_toks1, query_toks2)
                    new_embed = torch.cat([new_embed1, new_embed2], dim=0)
                    new_sim_matrix = self.compute_similarity_matrix(new_embed)
                    post_full_loss = self.compute_contrastive_loss(new_embed, labels)
                    post_selective_loss = self._compute_selective_loss_value(
                        new_embed, labels, selected_negatives,
                        strategy=action_info.get('strategy', 'hard') if action_info else 'hard',
                    )
                self._update_loss_tracking(post_full_loss)
                new_state = self.state_extractor.extract_state(
                    embeddings=new_embed,
                    labels=labels,
                    sim_matrix=new_sim_matrix,
                    current_step=self.global_step + 1,
                    training_progress=progress,
                    loss_ema=self.loss_ema,
                    loss_delta_ema=self.loss_delta_ema,
                    reward_ema=self.reward_ema,
                    bandit_posterior=self.action_selector.get_bandit_posterior(old_state),
                    sts_margin_ema=self.sts_margin_ema,
                )
            reward = self.compute_reward(
                old_state=old_state,
                new_state=new_state,
                pre_full_loss=pre_full_loss,
                post_full_loss=post_full_loss,
                strategy=action_info.get('strategy') if action_info else None,
                pre_selective_loss=pre_selective_loss,
                post_selective_loss=post_selective_loss,
                old_pair_stats=old_pair_stats,
                new_pair_stats=self.state_extractor.last_pair_stats,
                threshold=action_info.get('threshold') if action_info else None,
                pre_sim_matrix=sim_matrix.detach() if self._uses_threshold_weighting() else None,
                post_sim_matrix=new_sim_matrix,
                labels=labels,
            )
            self._update_reward_tracking(reward)

            self.action_selector.update(
                state=old_state,
                action_info=action_info,
                reward=reward,
                next_state=new_state,
                done=False,
            )

        # 记录RL训练信息
        self.training_history.append({
            'step': self.global_step,
            'epoch': current_epoch,
            'action': action,
            'action_info': action_info,
            'reward': reward,
            'loss': loss.item()
        })

        # 记录损失
        self.loss_history.append(loss.item())
        if reward != 0:
            self.reward_history.append(reward)

        # 更新步数
        self.global_step += 1

        return loss.item(), reward, action_info

    def get_training_stats(self):
        """获取训练统计信息"""
        stats = {
            'global_step': self.global_step,
            'current_epoch': self.current_epoch,
            'total_epochs': self.total_epochs,
            'loss': self.loss_history[-1] if self.loss_history else 0,
            'reward': self.reward_history[-1] if self.reward_history else 0,
            'avg_loss': np.mean(self.loss_history[-100:]) if self.loss_history else 0,
            'avg_reward': np.mean(self.reward_history[-100:]) if self.reward_history else 0
        }

        if self.use_rl:
            # 获取RL统计
            rl_stats = self.action_selector.get_action_stats()
            if rl_stats:
                stats.update({
                    'rl_training_stage': rl_stats['overall']['training_stage'],
                    'rl_training_progress': rl_stats['overall']['training_progress'],
                    'rl_algorithm': rl_stats['overall'].get('algorithm', 'ppo'),
                    'rl_memory_size': rl_stats['agent']['memory_size'],
                })

                action_stats = {}
                for action_idx in range(3):
                    action_def = self.action_selector.rl_agent.get_action_definition(action_idx)
                    if action_def:
                        count = self.action_selector.action_history.count(action_idx)
                        total = len(self.action_selector.action_history) or 1
                        action_stats[action_def['name']] = {
                            'count': count,
                            'percentage': count / total * 100,
                        }
                stats['action_stats'] = action_stats

        return stats

    def print_training_progress(self, batch_idx, print_freq=100):
        """打印训练进度"""
        if batch_idx % print_freq == 0:
            stats = self.get_training_stats()

            # print(f"\n=== Step {batch_idx}, Epoch {self.current_epoch}/{self.total_epochs} ===")
            print(f"Loss: {stats['loss']:.4f}")
            print(f"Avg_Loss: {stats['avg_loss']:.4f}")

            if self.use_rl:
                print(f"Reward: {stats['reward']:.4f}")
                print(f"Avg_Reward: {stats['avg_reward']:.4f}")
                # print(f"Stage: {stats['rl_training_stage']}, ε: {stats['rl_epsilon']:.3f}")
                # print(f"Memory: {stats['rl_memory_size']}")

                # if 'action_stats' in stats:
                #     print("Action Distribution:")
                #     for action_name, action_stat in stats['action_stats'].items():
                #         print(f"  {action_name}: {action_stat['count']}次 "
                #               f"({action_stat['percentage']:.1f}%), "
                #               f"Avg Reward: {action_stat['avg_reward']:.4f}")
            elif self.use_hardness_scheduler and self.threshold_history:
                print(f"Hardness_τ: {self.threshold_history[-1]:.4f}")
                print(f"Avg_Hardness_τ: {float(np.mean(self.threshold_history[-100:])):.4f}")

            print("=" * 50)

    def save_checkpoint(self, path):
        """保存检查点"""
        checkpoint = {
            'encoder_state_dict': self.encoder.state_dict(),
            'global_step': self.global_step,
            'current_epoch': self.current_epoch,
            'loss_history': self.loss_history,
            'reward_history': self.reward_history
        }

        if self.use_rl:
            # 保存RL组件
            self.action_selector.save_model(f"{path}_rl.pth")
            checkpoint['rl_training_history'] = self.training_history

        torch.save(checkpoint, f"{path}_trainer.pth")
        print(f"Checkpoint saved to {path}_trainer.pth")

    def load_checkpoint(self, path):
        """加载检查点"""
        checkpoint = torch.load(f"{path}_trainer.pth", map_location='cpu')

        self.encoder.load_state_dict(checkpoint['encoder_state_dict'])
        self.global_step = checkpoint['global_step']
        self.current_epoch = checkpoint['current_epoch']
        self.loss_history = checkpoint['loss_history']
        self.reward_history = checkpoint.get('reward_history', [])

        if self.use_rl and 'rl_training_history' in checkpoint:
            self.training_history = checkpoint['rl_training_history']
            # 加载RL模型
            self.action_selector.load_model(f"{path}_rl.pth")

        print(f"Checkpoint loaded from {path}_trainer.pth")