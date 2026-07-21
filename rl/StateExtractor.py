# StateExtractor.py
import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast
import numpy as np
from collections import deque
import heapq


class StateExtractor:
    """状态提取器：compact(16) / hybrid(16+单对) / attention(16+K对完整2D+1)"""

    GLOBAL_DIM = 24
    GLOBAL_DIM_V7 = 16
    GLOBAL_DIM_V7T = 24
    STATE_KEYS = (
        'pos_mean', 'pos_std', 'neg_mean', 'neg_p75', 'neg_p90', 'margin',
        'hard_ratio', 'neg_spread', 'diversity', 'norm_mean',
        'pos_trend', 'neg_trend', 'loss_ema', 'training_progress',
        'collapse_risk', 'loss_delta_ema',
        # v8: 策略决策增强特征
        'neg_p25', 'false_hard_ratio', 'mining_headroom', 'neg_skew',
        'medium_band_ratio', 'selective_potential', 'reward_ema_norm', 'prior_hard',
    )
    # v7t: 前16维与 v7 相同，后8维专门服务连续阈值 τ 决策
    STATE_KEYS_V7T = (
        'pos_mean', 'pos_std', 'neg_mean', 'neg_p75', 'neg_p90', 'margin',
        'hard_ratio', 'neg_spread', 'diversity', 'norm_mean',
        'pos_trend', 'neg_trend', 'loss_ema', 'training_progress',
        'collapse_risk', 'loss_delta_ema',
        'neg_q60', 'neg_q80', 'boundary_mass', 'mass_above_075',
        'sep_at_hint', 'tau_hint_norm', 'density_near_hint', 'prior_hard',
    )

    def __init__(self, batch_size=128, embedding_dim=768, config=None):
        self.batch_size = batch_size
        self.embedding_dim = embedding_dim or 768
        self.pair_state_dim = 2 * self.embedding_dim + 1
        self.total_samples = 2 * batch_size
        self.total_pairs = self.total_samples * (self.total_samples - 1) // 2

        self.config = config or {}
        self.rl_version = self.config.get('version', 'v9')
        self._v7_family = self.rl_version in ('v7', 'v7x', 'v7xl', 'v7p', 'v7e')
        self._v7t_family = self.rl_version in ('v7t', 'v7dw2rs')
        if self._v7t_family:
            self.global_dim = self.GLOBAL_DIM_V7T
            self.state_keys = self.STATE_KEYS_V7T
        elif self._v7_family:
            self.global_dim = self.GLOBAL_DIM_V7
            self.state_keys = self.STATE_KEYS[:self.GLOBAL_DIM_V7]
        else:
            self.global_dim = self.GLOBAL_DIM
            self.state_keys = self.STATE_KEYS
        self.state_mode = self.config.get('state_mode', 'hybrid')
        self.target_pairs = self.config.get('target_pairs', 200)
        self.min_neg_pairs = self.config.get('min_neg_pairs', 16)
        self.top_k_pairs = self.config.get('top_k_pairs', 8)
        self.thresh_min = float(self.config.get('thresh_min', 0.6))
        self.thresh_max = float(self.config.get('thresh_max', 0.9))

        if self.state_mode == 'attention':
            self.STATE_DIM = self.global_dim + self.top_k_pairs * self.pair_state_dim
        elif self.state_mode == 'hybrid':
            self.STATE_DIM = self.global_dim + self.pair_state_dim
        else:
            self.STATE_DIM = self.global_dim

        self.last_metrics = {}
        self.last_pair_stats = {}

        # 历史记录
        self.history = deque(maxlen=100)

        # 训练阶段跟踪
        self.training_progress = 0.0
        self.training_stage = 'early'  # early, middle, late

        self.trend_window = 20  # 趋势计算窗口大小
        # 趋势跟踪
        self.positive_mean_history = deque(maxlen=self.trend_window)
        self.negative_mean_history = deque(maxlen=self.trend_window)
        self.hard_ratio_history = deque(maxlen=self.trend_window)
        self.embedding_quality_history = deque(maxlen=self.trend_window)

    def extract_state(self, embeddings, labels, sim_matrix, current_step,
                      training_progress=0.0, loss_ema=None, loss_delta_ema=0.0,
                      reward_ema=None, bandit_posterior=None, sts_margin_ema=None):
        """
        提取 16 维状态向量，供 PPO 决策使用。
        """
        self.training_progress = training_progress
        if training_progress < 0.3:
            self.training_stage = 'early'
        elif training_progress < 0.7:
            self.training_stage = 'middle'
        else:
            self.training_stage = 'late'

        with autocast(enabled=False):
            embeddings = embeddings.detach().float()
            sim_matrix = sim_matrix.detach().float()
            metrics = self._compute_batch_metrics(
                embeddings, labels, sim_matrix, training_progress,
                loss_ema=loss_ema, loss_delta_ema=loss_delta_ema,
                reward_ema=reward_ema,
                bandit_posterior=bandit_posterior,
                sts_margin_ema=sts_margin_ema,
            )
            pair_stats, pair_vector = self._build_pair_states(embeddings, labels, sim_matrix)
            global_vector = self._metrics_to_state(metrics)
            if self.state_mode in ('hybrid', 'attention'):
                state_vector = np.concatenate([global_vector, pair_vector], axis=0)
            else:
                state_vector = global_vector

        self.last_metrics = metrics
        self.last_pair_stats = pair_stats

        self.positive_mean_history.append(metrics['pos_mean'])
        self.negative_mean_history.append(metrics['neg_mean'])
        self.hard_ratio_history.append(metrics['hard_ratio'])
        self.history.append({
            'step': current_step,
            'stage': self.training_stage,
            'state_dim': state_vector.shape[0],
        })
        return state_vector

    def metrics_from_state(self, state_vector):
        """从状态向量还原全局指标；hybrid 模式下只用前 16 维"""
        state = np.asarray(state_vector, dtype=np.float32).flatten()
        global_part = state[:self.global_dim]
        return {key: float(global_part[i]) for i, key in enumerate(self.state_keys)}

    def _build_pair_states(self, embeddings, labels, sim_matrix):
        """构造负样本对状态：hybrid=1 对，attention=top-K 对，每对 2D+1（1024 维模型即 2049）"""
        if self.state_mode == 'attention':
            return self._build_topk_pair_states(embeddings, labels, sim_matrix)
        return self._build_hardest_pair_state(embeddings, labels, sim_matrix)

    def _build_topk_pair_states(self, embeddings, labels, sim_matrix):
        """top-K 最难负样本对，每对 [emb_i, emb_j, sim] 共 2D+1 维"""
        batch_size = self.batch_size
        total_samples = self.total_samples
        device = sim_matrix.device
        k = self.top_k_pairs
        pair_dim = self.pair_state_dim

        if not torch.is_tensor(labels):
            labels = torch.as_tensor(labels, device=device)
        else:
            labels = labels.to(device)

        i_idx, j_idx = torch.triu_indices(total_samples, total_samples, offset=1, device=device)
        is_pos = (j_idx - i_idx) == batch_size
        neg_mask = ~is_pos
        neg_i = i_idx[neg_mask]
        neg_j = j_idx[neg_mask]
        neg_sims = sim_matrix[neg_i, neg_j]

        pair_matrix = torch.zeros(k, pair_dim, device=device, dtype=embeddings.dtype)
        if neg_sims.numel() == 0:
            pair_stats = self._empty_pair_stats()
            return pair_stats, pair_matrix.flatten().detach().cpu().numpy().astype(np.float32)

        actual_k = min(k, int(neg_sims.numel()))
        topk_idx = torch.topk(neg_sims, k=actual_k).indices
        hi = neg_i[topk_idx]
        hj = neg_j[topk_idx]
        sims = neg_sims[topk_idx]

        emb_i = F.normalize(embeddings[hi], p=2, dim=1)
        emb_j = F.normalize(embeddings[hj], p=2, dim=1)
        pair_matrix[:actual_k] = torch.cat([emb_i, emb_j, sims.unsqueeze(1)], dim=1)

        hardest_sim = float(sims[0].item())
        medium_sim = float(sims[actual_k // 2].item())
        pair_stats = {
            'hardest_sim': hardest_sim,
            'medium_sim': medium_sim,
            'topk_mean_sim': float(sims.mean().item()),
            'topk_sims': sims.detach().cpu().tolist(),
            'anchor_idx': int(hi[0].item()),
            'neg_idx': int(hj[0].item()),
            'num_pairs': actual_k,
        }
        return pair_stats, pair_matrix.flatten().detach().cpu().numpy().astype(np.float32)

    def _empty_pair_stats(self):
        return {
            'hardest_sim': 0.5,
            'medium_sim': 0.5,
            'topk_mean_sim': 0.5,
            'topk_sims': [],
            'anchor_idx': 0,
            'neg_idx': 1,
            'num_pairs': 0,
        }

    def _build_hardest_pair_state(self, embeddings, labels, sim_matrix):
        """构造单对 2D+1 状态：当前 batch 最难负样本对"""
        batch_size = self.batch_size
        total_samples = self.total_samples
        device = sim_matrix.device

        if not torch.is_tensor(labels):
            labels = torch.as_tensor(labels, device=device)
        else:
            labels = labels.to(device)

        i_idx, j_idx = torch.triu_indices(total_samples, total_samples, offset=1, device=device)
        is_pos = (j_idx - i_idx) == batch_size
        neg_mask = ~is_pos
        neg_i = i_idx[neg_mask]
        neg_j = j_idx[neg_mask]
        neg_sims = sim_matrix[neg_i, neg_j]

        if neg_sims.numel() == 0:
            pair_stats = self._empty_pair_stats()
            pair_vector = np.zeros(self.pair_state_dim, dtype=np.float32)
            pair_vector[-1] = 0.5
            return pair_stats, pair_vector

        hardest_idx = int(neg_sims.argmax().item())
        sorted_idx = int(torch.argsort(neg_sims)[neg_sims.numel() // 2].item())
        hi = int(neg_i[hardest_idx].item())
        hj = int(neg_j[hardest_idx].item())
        hardest_sim = float(neg_sims[hardest_idx].item())
        medium_sim = float(neg_sims[sorted_idx].item())

        emb_i = F.normalize(embeddings[hi], p=2, dim=0)
        emb_j = F.normalize(embeddings[hj], p=2, dim=0)
        pair_vector = torch.cat([emb_i, emb_j, emb_i.new_tensor([hardest_sim])])
        pair_stats = {
            'hardest_sim': hardest_sim,
            'medium_sim': medium_sim,
            'topk_mean_sim': hardest_sim,
            'topk_sims': [hardest_sim],
            'anchor_idx': hi,
            'neg_idx': hj,
            'num_pairs': 1,
        }
        return pair_stats, pair_vector.detach().cpu().numpy().astype(np.float32)

    def _select_sample_pairs(self, embeddings, labels, sim_matrix):
        """
        选择样本对策略

        早期: 随机采样200对（确保负样本对>正样本对）
        中后期: 粗筛出相似度高的200对
        """
        batch_size = self.batch_size
        total_samples = self.total_samples

        # 收集所有可能的样本对
        all_pairs = []
        pair_similarities = []
        pair_types = []  # 0=正样本对, 1=负样本对

        # 预先计算所有样本对的相似度（优化性能）
        similarity_cache = {}
        for i in range(total_samples):
            for j in range(i + 1, total_samples):
                pair_key = (i, j)
                # 直接从完整相似度矩阵获取
                sim = sim_matrix[i, j].item()
                similarity_cache[pair_key] = sim
                # 判断样本对类型
                is_positive = (labels[i] == labels[j] and abs(i - j) == batch_size)

                all_pairs.append(pair_key)
                pair_similarities.append(sim)
                pair_types.append(0 if is_positive else 1)

        # 分离正负样本对
        positive_pairs = [pair for pair, type_ in zip(all_pairs, pair_types) if type_ == 0]
        negative_pairs = [pair for pair, type_ in zip(all_pairs, pair_types) if type_ == 1]
        negative_similarities = [sim for pair, sim, type_ in zip(all_pairs, pair_similarities, pair_types) if
                                 type_ == 1]

        # # 确保负样本对数量足够
        # # if len(negative_pairs) < self.min_neg_pairs:
        # #     # 如果负样本对不足，使用所有负样本对
        # #     selected_negatives = negative_pairs
        # #     print(f"Warning: 负样本对不足，使用全部{len(negative_pairs)}个")
        # # else:
        #     # if self.training_stage == 'early':
        #     #     # 早期：随机采样负样本对
        #     #     indices = np.random.choice(len(negative_pairs),
        #     #                                min(self.target_pairs - len(positive_pairs), len(negative_pairs)),
        #     #                                replace=False)
        #     #     selected_negatives = [negative_pairs[i] for i in indices]
        #     # else:
        # 中后期：选择相似度高的负样本对（困难负样本）
        # 使用堆排序选择Top-K
        if len(negative_similarities) > 0:
            # 获取相似度最高的负样本对
            k = min(self.target_pairs - len(positive_pairs), len(negative_pairs))  # min(10000-200,79600)

            # 使用堆选择Top-K
            heap = []
            for idx, sim in enumerate(negative_similarities):
                if len(heap) < k:
                    heapq.heappush(heap, (sim, idx))
                elif sim > heap[0][0]:
                    heapq.heappop(heap)
                    heapq.heappush(heap, (sim, idx))

            # 获取索引
            top_indices = [idx for _, idx in heap]
            selected_negatives = [negative_pairs[idx] for idx in top_indices]
        else:
            selected_negatives = []

        # 组合正负样本对
        selected_pairs = positive_pairs + selected_negatives

        # 随机打乱顺序
        # np.random.shuffle(selected_pairs)

        return selected_pairs, similarity_cache

    def _build_state_vector(self, embeddings, selected_pairs, similarity_cache):
        """
        构建状态向量：每对[2049维]，共512对

        每对包含:
        - 第一个样本嵌入: 1024维
        - 第二个样本嵌入: 1024维
        - 相似度值: 1维
        """
        state_components = []

        for i, j in selected_pairs:
            # 获取嵌入
            emb_i = embeddings[i]
            emb_j = embeddings[j]

            # 从缓存中获取相似度，避免重复计算
            similarity_value = similarity_cache[(i, j)]
            similarity = torch.tensor(similarity_value, device=embeddings.device)

            # 构建该对的状态：拼接嵌入 + 相似度
            pair_state = torch.cat([
                emb_i,  # 1024维
                emb_j,  # 1024维
                similarity.unsqueeze(0)  # 1维
            ], dim=0)  # 总共2049维

            state_components.append(pair_state)

        # # 如果不足512对，用零向量填充
        # if len(state_components) < self.target_pairs:
        #     padding_needed = self.target_pairs - len(state_components)
        #     zero_vector = torch.zeros(self.state_dims, device=embeddings.device)
        #     for _ in range(padding_needed):
        #         state_components.append(zero_vector)

        # 拼接所有对的状态
        full_state = torch.cat(state_components, dim=0)  # [512*2049 = 1,049,088维]

        return full_state

    def _compute_batch_metrics(self, embeddings, labels, sim_matrix, training_progress,
                               loss_ema=None, loss_delta_ema=0.0, reward_ema=None,
                               bandit_posterior=None, sts_margin_ema=None):
        batch_size = self.batch_size
        total_samples = self.total_samples
        device = sim_matrix.device

        if not torch.is_tensor(labels):
            labels = torch.as_tensor(labels, device=device)
        else:
            labels = labels.to(device)

        idx = torch.arange(batch_size, device=device)
        pos_sims = sim_matrix[idx, idx + batch_size]
        pos_mean = float(pos_sims.mean().item())
        pos_std = float(pos_sims.std(unbiased=False).item()) if batch_size > 1 else 0.1

        i_idx, j_idx = torch.triu_indices(total_samples, total_samples, offset=1, device=device)
        pair_sims = sim_matrix[i_idx, j_idx]
        is_pos = (j_idx - i_idx) == batch_size
        neg_sims = pair_sims[~is_pos]

        if neg_sims.numel() == 0:
            neg_mean = 0.5
            neg_p25 = neg_p75 = neg_p90 = neg_median = 0.5
            hard_ratio = 0.5
            neg_spread = 0.0
            false_hard_ratio = 0.0
            medium_band_ratio = 0.0
            neg_q60 = neg_q80 = 0.5
            boundary_mass = 0.0
            mass_above_075 = 0.0
            sep_at_hint = 0.0
            tau_hint_norm = 0.5
            density_near_hint = 0.0
            hard_mass = easy_mass = 0.0
        else:
            neg_mean = float(neg_sims.mean().item())
            neg_p25 = float(torch.quantile(neg_sims, 0.25).item())
            neg_median = float(torch.quantile(neg_sims, 0.50).item())
            neg_p75 = float(torch.quantile(neg_sims, 0.75).item())
            neg_p90 = float(torch.quantile(neg_sims, 0.90).item())
            dyn_thresh = neg_mean + 0.5 * float(neg_sims.std(unbiased=False).item())
            hard_ratio = float((neg_sims > dyn_thresh).float().mean().item())
            neg_spread = neg_p90 - neg_p25
            false_hard_ratio = float((neg_sims > pos_mean).float().mean().item())
            medium_band_ratio = float(
                ((neg_sims >= neg_p25) & (neg_sims <= neg_p75)).float().mean().item()
            )
            # v7t: 阈值决策相关特征
            neg_q60 = float(torch.quantile(neg_sims, 0.60).item())
            neg_q80 = float(torch.quantile(neg_sims, 0.80).item())
            boundary_mass = float(
                ((neg_sims >= self.thresh_min) & (neg_sims <= self.thresh_max)).float().mean().item()
            )
            mass_above_075 = float((neg_sims > 0.75).float().mean().item())
            # 用 neg_q75 作为当前阈值 hint：在 hint 处硬/易负样本的 mean 差（分离度）
            tau_hint = float(np.clip(neg_p75, self.thresh_min, self.thresh_max))
            hard_at = neg_sims[neg_sims > tau_hint]
            easy_at = neg_sims[neg_sims <= tau_hint]
            if hard_at.numel() > 0 and easy_at.numel() > 0:
                sep_at_hint = float((hard_at.mean() - easy_at.mean()).item())
                hard_mass = float(hard_at.numel()) / float(neg_sims.numel())
                easy_mass = 1.0 - hard_mass
            else:
                sep_at_hint = 0.0
                hard_mass = easy_mass = 0.0
            tau_hint_norm = float(
                (tau_hint - self.thresh_min) / max(self.thresh_max - self.thresh_min, 1e-6)
            )
            band = 0.05
            density_near_hint = float(
                ((neg_sims >= tau_hint - band) & (neg_sims <= tau_hint + band)).float().mean().item()
            )

        margin = pos_mean - neg_p75
        mining_headroom = neg_p90 - neg_mean
        neg_skew = float((neg_p90 - neg_median) / (neg_spread + 1e-6))
        selective_potential = float(np.clip(neg_p75 - neg_p25, 0.0, 1.0))
        embedding_quality = self._compute_embedding_quality(embeddings)
        diversity = float(embedding_quality[2])
        norm_mean = float(embedding_quality[0])
        collapse_risk = float(np.clip(1.0 - diversity, 0.0, 1.0))
        pos_trend = self._compute_trend(self.positive_mean_history)
        neg_trend = self._compute_trend(self.negative_mean_history, invert=True)
        loss_ema_norm = float(np.tanh((loss_ema or 0.0) * 5.0))
        reward_ema_norm = float(np.tanh((reward_ema or 0.0) * 0.5))
        if sts_margin_ema is not None:
            sts_gap_norm = float(np.tanh((margin - float(sts_margin_ema)) * 12.0))
            reward_ema_norm = 0.5 * reward_ema_norm + 0.5 * sts_gap_norm

        heuristic_hard = float(np.clip(
            0.35
            + 0.35 * hard_ratio
            + 0.20 * max(0.0, margin - 0.15)
            - 0.40 * collapse_risk,
            0.05, 0.95,
        ))
        if self._v7t_family:
            # 阈值任务：prior 跟随 τ hint（neg_p75 归一化），再与启发式融合
            prior_hard = float(np.clip(
                0.55 * tau_hint_norm + 0.45 * heuristic_hard,
                0.05, 0.95,
            ))
        elif self.rl_version == 'v7':
            prior_hard = heuristic_hard
        elif bandit_posterior is not None and len(bandit_posterior) >= 3:
            posterior = np.asarray(bandit_posterior, dtype=np.float64)
            posterior = posterior / max(posterior.sum(), 1e-8)
            prior_hard = float(np.clip(
                0.45 * heuristic_hard + 0.55 * posterior[2],
                0.05, 0.95,
            ))
        else:
            prior_hard = heuristic_hard

        return {
            'pos_mean': pos_mean,
            'pos_std': pos_std,
            'neg_mean': neg_mean,
            'neg_p75': neg_p75,
            'neg_p90': neg_p90,
            'margin': margin,
            'hard_ratio': hard_ratio,
            'neg_spread': neg_spread,
            'diversity': diversity,
            'norm_mean': norm_mean,
            'pos_trend': pos_trend,
            'neg_trend': neg_trend,
            'loss_ema': loss_ema_norm,
            'training_progress': float(training_progress),
            'collapse_risk': collapse_risk,
            'loss_delta_ema': float(np.clip(loss_delta_ema, -1.0, 1.0)),
            'neg_p25': neg_p25,
            'false_hard_ratio': false_hard_ratio,
            'mining_headroom': mining_headroom,
            'neg_skew': float(np.clip(neg_skew, 0.0, 3.0)),
            'medium_band_ratio': medium_band_ratio,
            'selective_potential': selective_potential,
            'reward_ema_norm': reward_ema_norm,
            'prior_hard': prior_hard,
            # v7t threshold-aware extras
            'neg_q60': neg_q60,
            'neg_q80': neg_q80,
            'boundary_mass': boundary_mass,
            'mass_above_075': mass_above_075,
            'sep_at_hint': float(np.clip(sep_at_hint, -1.0, 1.0)),
            'tau_hint_norm': float(np.clip(tau_hint_norm, 0.0, 1.0)),
            'density_near_hint': density_near_hint,
            'hard_mass': hard_mass,
            'easy_mass': easy_mass,
        }

    def _metrics_to_state(self, metrics):
        return np.array([metrics[key] for key in self.state_keys], dtype=np.float32)

    def _compute_state_features(self, embeddings, labels, sim_matrix, current_step):
        """兼容旧接口"""
        metrics = self._compute_batch_metrics(
            embeddings, labels, sim_matrix, self.training_progress
        )
        return self._metrics_to_state(metrics)

    def _compute_hard_ratio(self, sim_matrix, labels, threshold=0.5):
        """向量化计算负样本对中相似度超过阈值的比例"""
        batch_size = self.batch_size
        total_samples = self.total_samples
        device = sim_matrix.device

        if not torch.is_tensor(labels):
            labels = torch.as_tensor(labels, device=device)
        else:
            labels = labels.to(device)

        i_idx, j_idx = torch.triu_indices(total_samples, total_samples, offset=1, device=device)
        is_pos = (j_idx - i_idx) == batch_size
        neg_sims = sim_matrix[i_idx, j_idx][~is_pos]

        if neg_sims.numel() == 0:
            return 0.5
        return (neg_sims > threshold).float().mean().item()

    def _compute_trend(self, history, invert=False):
        """计算历史序列趋势；invert=True 时下降趋势为正奖励"""
        if len(history) < 3:
            return 0.0

        recent_points = min(5, len(history))
        recent_values = list(history)[-recent_points:]
        x = np.arange(recent_points)
        y = np.array(recent_values, dtype=np.float32)

        if len(y) < 2 or np.all(y == y[0]):
            return 0.0

        A = np.vstack([x, np.ones(len(x))]).T
        slope, _ = np.linalg.lstsq(A, y, rcond=None)[0]
        trend = float(np.tanh(slope * 10))
        return -trend if invert else trend

    def _compute_embedding_quality(self, embeddings):
        """计算嵌入质量特征（范数用张量，多样性一次同步到 CPU）"""
        norms = torch.norm(embeddings, p=2, dim=1)
        norm_mean = norms.mean().item()
        norm_std = norms.std(unbiased=False).item() if norms.numel() > 1 else 0.0

        if embeddings.shape[0] > 10:
            centered = embeddings - embeddings.mean(dim=0, keepdim=True)
            cov_matrix = centered.T @ centered / max(centered.shape[0] - 1, 1)
            eigenvalues = torch.linalg.eigvalsh(cov_matrix)
            eigenvalues = eigenvalues[eigenvalues > 0]
            if eigenvalues.numel() > 0:
                sum_eig = eigenvalues.sum()
                sum_sq_eig = (eigenvalues ** 2).sum()
                effective_dim = (sum_eig ** 2) / (sum_sq_eig + 1e-8)
                diversity = (effective_dim / eigenvalues.numel()).item()
            else:
                diversity = 0.5
        else:
            diversity = 0.5

        return np.array([norm_mean, norm_std, diversity], dtype=np.float32)

    def _extract_similarity_stats(self, state_vector):
        # 多维状态计算奖励使用
        """从状态向量中提取正负样本对的相似度统计"""
        # state_vector的形状应该是 [n_pairs * 1537]
        # 每2049维包含：1024+1024+1，最后1维是相似度

        n_pairs = self.target_pairs  # 10000
        batch_size = self.batch_size  # 200

        # 将状态向量重塑为 [n_pairs, 2049]
        state_matrix = state_vector.view(n_pairs, self.state_dims)

        # 提取所有对的相似度（最后一列）
        all_similarities = state_matrix[:, -1]  # [n_pairs]

        # 我们需要知道哪些是正样本对，哪些是负样本对，状态向量中前batch_size对是正样本对
        pos_similarities = all_similarities[:batch_size]
        neg_similarities = all_similarities[batch_size:]
        # 计算均值
        pos_mean = torch.mean(pos_similarities).item() if len(pos_similarities) > 0 else 0.5
        neg_mean = torch.mean(neg_similarities).item() if len(neg_similarities) > 0 else 0.5

        return pos_mean, neg_mean

    def extract_summary_features(self, full_state_vector):
        """
        从完整的2049*512维状态中提取5维摘要特征（可选）

        用于监控和调试，不用于RL决策
        """
        # 将状态向量重塑为[200, 2049]
        n_pairs = self.target_pairs
        state_matrix = full_state_vector.view(n_pairs, self.state_dims)

        # 分离相似度（最后一列）
        similarities = state_matrix[:, -1]  # [512]

        # 分离嵌入
        embeddings_combined = state_matrix[:, :-1]  # [512, 2048]

        # 提取统计特征
        features = []

        # 1. 平均相似度
        features.append(torch.mean(similarities).item())

        # 2. 相似度方差
        features.append(torch.var(similarities).item())

        # 3. 高相似度比例（>0.5）
        hard_ratio = (similarities > 0.5).float().mean().item()
        features.append(hard_ratio)

        # 4. 嵌入多样性（计算嵌入间的平均距离）
        if n_pairs > 1:
            # 采样计算嵌入多样性
            sample_size = min(50, n_pairs)
            indices = torch.randperm(n_pairs)[:sample_size]
            sample_embeddings = embeddings_combined[indices]

            # 计算平均余弦距离
            norms = torch.norm(sample_embeddings, p=2, dim=1, keepdim=True)
            normalized = sample_embeddings / (norms + 1e-8)
            cos_sim = torch.mm(normalized, normalized.t())
            avg_distance = 1 - cos_sim.mean().item()
        else:
            avg_distance = 0.5
        features.append(avg_distance)

        # 5. 嵌入能量（平均L2范数）
        embedding_energy = torch.mean(torch.norm(embeddings_combined, p=2, dim=1)).item()
        features.append(embedding_energy)

        return torch.tensor(features, dtype=torch.float32)


    def get_sampling_stats(self):
        """获取采样统计"""
        if not self.history:
            return None

        latest = self.history[-1]
        stats = {
            'stage': latest['stage'],
            'n_pairs': latest.get('n_pairs', self.top_k_pairs if self.state_mode == 'attention' else 1),
            'state_dim': latest['state_dim'],
            'total_pairs_in_history': len(self.history)
        }

        return stats