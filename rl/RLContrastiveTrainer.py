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
        self.action_selector = AdaptiveStrategySelector(
            # state_dim=state_extractor_config.get('target_pairs') * state_extractor_config.get('state_dim'),  # 10000对 × 1537/2049维/对
            state_dim=state_extractor_config.get('state_dim'),
            config=action_selector_config
        )

        # RL训练参数
        self.rl_training_params = {
            'epsilon': self.rl_config.get('epsilon_start', 0.1),
            'gamma': self.rl_config.get('gamma', 0.95),
            'learning_rate': self.rl_config.get('learning_rate', 1e-4)
        }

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

    # 在RLContrastiveTrainer.py中修改filter_negatives_by_action方法
    def filter_negatives_by_action(self, embeddings, labels, action_info, sim_matrix=None):
        """根据RL动作过滤负样本（多粒度版本）"""
        batch_size = self.batch_size
        total_samples = 2 * batch_size

        # 获取选择的组（从action_info中）
        selected_groups = action_info.get('selected_groups', [])

        # 收集符合组选择的负样本对
        selected_negatives = []

        for i in range(total_samples):
            for j in range(i + 1, total_samples):
                if labels[i] != labels[j]:  # 负样本对
                    sim = sim_matrix[i, j].item() if i < sim_matrix.shape[0] and j < sim_matrix.shape[1] else 0

                    # 确定所属组
                    group_idx = min(int(sim * 20), 19)

                    # 如果这个组被选中
                    if group_idx in selected_groups:
                        selected_negatives.append((i, j))

        # # 限制负样本数量（避免太多）
        # max_negatives = batch_size * 5  # 每个正样本最多5个负样本
        # if len(selected_negatives) > max_negatives:
        #     # 计算相似度用于选择
        #     similarities = []
        #     for i, j in selected_negatives:
        #         sim = sim_matrix[i, j].item() if i < sim_matrix.shape[0] and j < sim_matrix.shape[1] else 0
        #         similarities.append(sim)
        #
        #     # 根据策略选择负样本
        #     strategy_name = action_info.get('strategy_name', '')
        #
        #     if '简单' in strategy_name:
        #         # 简单策略：选择相似度低的（简单负样本）
        #         sorted_indices = np.argsort(similarities)  # 升序，相似度低的在前
        #         selected = [selected_negatives[i] for i in sorted_indices[:max_negatives]]
        #     elif '困难' in strategy_name:
        #         # 困难策略：选择相似度高的（困难负样本）
        #         sorted_indices = np.argsort(similarities)[::-1]  # 降序，相似度高的在前
        #         selected = [selected_negatives[i] for i in sorted_indices[:max_negatives]]
        #     else:
        #         # 平衡策略：选择中等相似度的
        #         # 计算每个样本对的难度分数（离0.5的距离越小，难度越适中）
        #         difficulty_scores = [abs(sim - 0.5) for sim in similarities]
        #         sorted_indices = np.argsort(difficulty_scores)  # 距离0.5最近的在前面
        #         selected = [selected_negatives[i] for i in sorted_indices[:max_negatives]]
        # else:
        #     selected = selected_negatives

        return selected_negatives

    def compute_contrastive_loss_with_selection(self, embeddings, labels, selected_negatives, temperature=0.04):
        """使用选择的负样本计算对比损失"""
        """使用向量化操作计算选择对比损失"""
        batch_size = self.batch_size
        total_samples = 2 * batch_size
        device = embeddings.device
        # 确保标签在相同设备
        if labels.device != device:
            labels = labels.to(device)

        # 1. 归一化嵌入
        embeddings_norm = F.normalize(embeddings, p=2, dim=1)

        # 2. 构建选择掩码
        selection_mask = torch.zeros(total_samples, total_samples,
                                     dtype=torch.bool, device=device)
        for i, j in selected_negatives:
            if i < total_samples and j < total_samples:
                selection_mask[i, j] = True
                selection_mask[j, i] = True

        # 3. 计算相似度矩阵
        sim_matrix = torch.mm(embeddings_norm, embeddings_norm.T) / temperature

        # 4. 创建正样本掩码
        positive_mask = torch.zeros(total_samples, total_samples,
                                    dtype=torch.bool, device=device)
        for i in range(batch_size):
            positive_mask[i, i + batch_size] = True
            positive_mask[i + batch_size, i] = True

        # 5. 获取正样本相似度
        pos_indices = torch.zeros(total_samples, dtype=torch.long, device=device)
        for i in range(total_samples):
            pos_indices[i] = i + batch_size if i < batch_size else i - batch_size

        pos_sims = sim_matrix[torch.arange(total_samples, device=device), pos_indices]

        # 6. 构建负样本掩码
        # 条件：被选择 + 不是正样本 + 标签不同 + 不是自身
        labels_expanded = labels.unsqueeze(0)
        label_diff_mask = (labels_expanded != labels_expanded.T)

        self_mask = torch.eye(total_samples, dtype=torch.bool, device=device)

        negative_mask = (selection_mask &
                         ~positive_mask &
                         label_diff_mask &
                         ~self_mask)

        # 7. 计算每个anchor的负样本指数和
        exp_sim_matrix = torch.exp(sim_matrix)
        neg_sums = torch.sum(exp_sim_matrix * negative_mask.float(), dim=1)

        # 8. 只考虑有负样本的anchor
        mask = neg_sums > 0

        # 9. 计算损失
        denominators = torch.exp(pos_sims[mask]) + neg_sums[mask]
        denominators = torch.clamp(denominators, min=1e-8)

        losses = -torch.log(torch.exp(pos_sims[mask]) / denominators)

        return torch.mean(losses)

    ## 8维状态向量的reward
    def compute_reward(self, old_state, new_state):
        """计算RL奖励 - 基于新的状态特征"""
        # 状态现在是6维数组
        # old_state和new_state都是[6]的numpy数组

        # 1. 正样本相似度改进奖励
        pos_improvement = new_state[0] - old_state[0]  # 索引0是正样本均值
        # 使用非线性变换
        pos_reward = np.tanh(pos_improvement * 10) * 5.0  # 限制在[-5, 5]

        # 2. 负样本相似度改进奖励（希望降低）
        neg_improvement = old_state[2] - new_state[2]  # 索引2是负样本均值
        neg_reward = np.tanh(neg_improvement * 10) * 3.0  # 限制在[-3, 3]

        # # 3. 嵌入质量改进奖励
        # 嵌入范数均值：适中为好（太大可能过拟合，太小可能欠拟合）
        old_norm_mean = old_state[5]
        new_norm_mean = new_state[5]
        # 理想范数均值约为1.0（归一化后）
        ideal_norm = 1.0
        norm_improvement = abs(old_norm_mean - ideal_norm) - abs(new_norm_mean - ideal_norm)
        # norm_reward = norm_improvement * 1.0
        norm_reward = np.tanh(norm_improvement * 5) * 2.0  # 限制在[-2, 2]

        # 4. 稀疏奖励（重要里程碑）
        milestone_reward = 0.0
        if new_state[0] > 0.7:  # 正样本相似度高
            milestone_reward += 5.0
        if new_state[2] < 0.2:  # 负样本相似度低
            milestone_reward += 5.0

        # 总奖励
        # 加权组合
        weights = {
            'pos': 1.5,  # 正样本改进最重要
            'neg': 1.2,  # 负样本改进次重要
            'norm': 0.8,  # 范数稳定性
            'milestone': 2.0,  # 里程碑奖励（稀疏但重要）
        }

        total_reward = (
                weights['pos'] * pos_reward +
                weights['neg'] * neg_reward +
                weights['norm'] * norm_reward +
                weights['milestone'] * milestone_reward
        )

        # 最终裁剪
        # total_reward = np.clip(total_reward, -10.0, 10.0)
        # total_reward = pos_reward + neg_reward + norm_reward

        return total_reward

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

    def train_step(self, args, query_toks1, query_toks2, optimizer, current_epoch, total_epochs, scaler):
        """带RL的对比学习训练步骤"""
        self.current_epoch = current_epoch
        self.total_epochs = total_epochs
        progress = current_epoch / total_epochs

        # start= time.time()
        # ========== 1. 前向传播（旧状态） ==========
        with torch.no_grad():
            # 计算嵌入
            query_embed1, query_embed2 = self.compute_embeddings(query_toks1, query_toks2)
            # 构建完整数据
            query_embed = torch.cat([query_embed1, query_embed2], dim=0)  # [256, 1024]
            # 计算完整相似度矩阵
            sim_matrix = self.compute_similarity_matrix(query_embed) # [256, 256]
            labels = torch.arange(self.batch_size)
            labels = torch.cat([labels, labels], dim=0)  # [256]

            # 提取旧状态（高维）
            if self.use_rl:
                old_state = self.state_extractor.extract_state(
                    embeddings=query_embed,
                    labels=labels,
                    sim_matrix=sim_matrix,
                    current_step=self.global_step,
                    training_progress=progress
                )
        # end = time.time()
        # training_time = end - start
        # training_second = int(training_time % 60)
        # LOGGER.info(f"1. 前向传播（旧状态）! {training_second} seconds")
        # start = time.time()
        # ========== 2. RL动作选择 ==========
        if self.use_rl:
            # 更新训练阶段
            self.action_selector.update_training_stage(progress)

            # 选择动作
            action, selected_groups, action_info = self.action_selector.select_action(state_vector=old_state)

            # 根据动作过滤负样本
            selected_negatives = self.filter_negatives_by_action(
                embeddings=query_embed,
                labels=labels,
                action_info=action_info,  # 传递action_info而不是action
                sim_matrix=sim_matrix
            )
            # print(f"根据动作过滤负样本数量: {len(selected_negatives)}")
        else:
            action = None
            action_info = None
            selected_negatives = None

        # start = time.time()
        # ========== 3. 计算对比损失（需要梯度） ==========
        # 重新计算需要梯度的嵌入
        query_embed1_grad, query_embed2_grad = self.compute_embeddings(query_toks1, query_toks2)
        query_embed_grad = torch.cat([query_embed1_grad, query_embed2_grad], dim=0)

        # 计算损失
        if self.use_rl and selected_negatives is not None:
            # 使用RL选择的负样本计算损失
            loss = self.compute_contrastive_loss_with_selection(
                embeddings=query_embed_grad,
                labels=labels,
                selected_negatives=selected_negatives,
                temperature = self.infoNCE_tau
            )
            # print(f"使用RL选择的负样本计算损失: {loss}")
            # loss1 = self.compute_contrastive_loss(query_embed_grad, labels)
            # print(f"使用标准对比损失: {loss1}")
        else:
            # 使用标准对比损失
            loss = self.compute_contrastive_loss(query_embed_grad, labels)
        # end = time.time()
        # training_time = end - start
        # training_second = int(training_time % 60)
        # LOGGER.info(f"3. 计算对比损失（需要梯度） {training_second} seconds")
        # start = time.time()
        # ========== 4. 反向传播和更新编码器 ==========
        if args.amp: # 采用混合精度
            with autocast():
                scaler.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), 1.0)
            optimizer.step()
        # end = time.time()
        # training_time = end - start
        # training_second = int(training_time % 60)
        # LOGGER.info(f"4. 反向传播和更新编码器 {training_second} seconds")
        # start = time.time()
        # ========== 5. RL更新（用新状态计算奖励） ==========
        reward = 0
        if self.use_rl:
            with torch.no_grad():  # wyj
                # 重新计算新状态
                new_query_embed1, new_query_embed2 = self.compute_embeddings(query_toks1, query_toks2)
                new_query_embed = torch.cat([new_query_embed1, new_query_embed2], dim=0)
                # 计算完整相似度矩阵
                new_sim_matrix = self.compute_similarity_matrix(new_query_embed)  # [256, 256]

                # 提取新状态（高维）
                new_state = self.state_extractor.extract_state(
                    embeddings=new_query_embed,
                    labels=labels,
                    sim_matrix=new_sim_matrix,
                    current_step=self.global_step + 1,
                    training_progress=progress
                )
            # print(f"action: {action}")
            # 计算奖励
            reward = self.compute_reward(
                old_state=old_state,
                new_state=new_state
            )
            # 更新RL智能体
            self.action_selector.update(
                state=old_state,
                action=action,
                reward=reward,
                next_state=new_state,
                done=False
            )

        # end = time.time()
        # training_time = end - start
        # training_second = int(training_time % 60)
        # LOGGER.info(f"5. RL更新（用新状态计算奖励）! {training_second} seconds")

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
                    'rl_memory_size': rl_stats['ppo']['memory_size']
                })

                # 动作统计
                action_stats = {}
                for action_idx in range(3):
                    if action_idx in rl_stats:
                        action_stat = rl_stats[action_idx]
                        action_stats[action_stat['name']] = {
                            'count': action_stat['count'],
                            'percentage': action_stat['percentage'],
                            'avg_reward': action_stat.get('avg_reward', 0)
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