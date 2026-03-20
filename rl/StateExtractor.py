# StateExtractor.py
import torch
import torch.nn.functional as F
import numpy as np
from collections import deque
import heapq


class StateExtractor:
    """状态提取器：使用512对样本构建2049维状态向量"""

    def __init__(self, batch_size=128, embedding_dim=1024, config=None):
        self.batch_size = batch_size
        self.embedding_dim = embedding_dim
        self.total_samples = 2 * batch_size  # 256
        self.total_pairs = self.total_samples * (self.total_samples - 1) // 2  # 32,640

        # 配置
        self.config = config or {}
        self.vector_dims = config.get('vector_dim')
        self.state_dims = config.get('state_dim')
        self.target_pairs = config.get('target_pairs')  # 状态向量目标采样200对
        self.min_neg_pairs = config.get('min_neg_pairs')  # 最少负样本对数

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

    def extract_state(self, embeddings, labels, sim_matrix, current_step, training_progress=0.0):
        """
        提取状态向量：使用512对样本构建2049维状态

        参数:
            embeddings: [256, 1024] 嵌入矩阵
            labels: [256] 标签
            current_step: 当前训练步数
            training_progress: 训练进度 [0, 1]

        返回: 状态向量 [512*2049 = 1,049,088维]
        """
        # 更新训练阶段
        self.training_progress = training_progress
        if training_progress < 0.3:
            self.training_stage = 'early'
        elif training_progress < 0.7:
            self.training_stage = 'middle'
        else:
            self.training_stage = 'late'

        # ### (1) 8维向量 ###
        # 构建状态向量
        state_vector = self._compute_state_features(embeddings, labels, sim_matrix, current_step)
        # 更新趋势历史
        if len(state_vector) >= 3:
            self.positive_mean_history.append(state_vector[0])
            self.negative_mean_history.append(state_vector[2])  # 负样本均值在索引2
            self.hard_ratio_history.append(state_vector[3])  # 困难比例在索引3
        # 记录历史
        self.history.append({
            'step': current_step,
            'stage': self.training_stage,
            'state_dim': state_vector.shape[0]
        })

        ### (2) 768*768+1=1537维向量 ###
        # # 采样或筛选样本对
        # selected_pairs, similarity_cache = self._select_sample_pairs(embeddings, labels, sim_matrix)
        # # 构建状态向量：每对包含两个嵌入[2048] + 相似度[1] = 2049维
        # state_vector = self._build_state_vector(embeddings, selected_pairs, similarity_cache)
        # # 记录历史
        # self.history.append({
        #     'step': current_step,
        #     'stage': self.training_stage,
        #     'n_pairs': len(selected_pairs),
        #     'state_dim': state_vector.shape[0]
        # })

        return state_vector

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

    def _compute_state_features(self, embeddings, labels, sim_matrix, current_step):
        """
        计算6个关键特征作为8维状态向量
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
        # positive_pairs = [pair for pair, type_ in zip(all_pairs, pair_types) if type_ == 0]
        # negative_pairs = [pair for pair, type_ in zip(all_pairs, pair_types) if type_ == 1]
        pos_similarities = [sim for pair, sim, type_ in zip(all_pairs, pair_similarities, pair_types) if
                                 type_ == 0]
        neg_similarities = [sim for pair, sim, type_ in zip(all_pairs, pair_similarities, pair_types) if
                                 type_ == 1]


        # # 从缓存中获取选择对的相似度
        # similarity_components = []
        # for i, j in selected_pairs:
        #     # 从缓存中获取相似度，避免重复计算
        #     similarity_value = similarity_cache[(i, j)]
        #     similarity_components.append(similarity_value)
        #
        # # 提取所有对的相似度
        # all_similarities = similarity_components
        # # 我们需要知道哪些是正样本对，哪些是负样本对，状态向量中前batch_size对是正样本对
        # pos_similarities = all_similarities[:batch_size]
        # neg_similarities = all_similarities[batch_size:]

        # 1. 正样本对相似度均值
        pos_mean = np.mean(pos_similarities) if len(pos_similarities) > 0 else 0.5

        # 2. 正样本对相似度方差
        pos_std = np.std(pos_similarities) if len(pos_similarities) > 2 else 0.1  # 默认方差

        # 3. 负样本对相似度均值
        neg_mean = np.mean(neg_similarities) if len(neg_similarities) > 0 else 0.5

        # 4. 困难负样本比例（所有负样本，阈值0.5）
        hard_ratio = self._compute_hard_ratio(sim_matrix, labels)

        # 5. 训练趋势（基于历史变化）
        trend = self._compute_trend(current_step)

        # 6. 计算嵌入质量特征
        embedding_quality = self._compute_embedding_quality(embeddings)

        # 构建状态向量
        state_vector = np.array([
            pos_mean,  # 特征1: 正样本相似度均值
            pos_std,  # 特征2: 正样本相似度方差
            neg_mean,  # 特征3: 负样本相似度均值
            hard_ratio,  # 特征4: 困难负样本比例
            trend,  # 特征5: 训练趋势
            embedding_quality[0],  # 特征6: 嵌入质量
            embedding_quality[1],
            embedding_quality[2]
        ], dtype=np.float32)

        return state_vector

    def _compute_hard_ratio(self, sim_matrix, labels, threshold=0.5):
        """计算所有负样本的困难比例"""
        batch_size = self.batch_size
        total_samples = self.total_samples

        # 抽样计算以提高效率
        sample_size = min(1000, self.total_pairs - batch_size)
        total_negatives = 0
        hard_negatives = 0

        max_attempts = sample_size * 10

        for _ in range(max_attempts):
            if total_negatives >= sample_size:
                break

            i = np.random.randint(0, total_samples)
            j = np.random.randint(0, total_samples)

            if i >= j:
                continue

            # 检查是否是负样本对
            is_negative = not (labels[i] == labels[j] and abs(i - j) == batch_size)

            if is_negative and i < sim_matrix.shape[0] and j < sim_matrix.shape[1]:
                total_negatives += 1
                sim = sim_matrix[i, j].item()
                if sim > threshold:
                    hard_negatives += 1

        if total_negatives == 0:
            return 0.5  # 默认值

        return hard_negatives / total_negatives

    def _compute_trend(self, current_step):
        """计算训练趋势"""
        if len(self.positive_mean_history) < 3:
            return 0.0  # 没有足够历史数据

        # 计算最近几个点的趋势
        recent_points = min(5, len(self.positive_mean_history))
        recent_values = list(self.positive_mean_history)[-recent_points:]

        # 简单线性回归计算趋势
        x = np.arange(recent_points)
        y = np.array(recent_values)

        if len(y) < 2 or np.all(y == y[0]):
            return 0.0

        # 计算斜率（趋势）
        A = np.vstack([x, np.ones(len(x))]).T
        slope, _ = np.linalg.lstsq(A, y, rcond=None)[0]

        # 归一化趋势值到[-1, 1]范围
        normalized_trend = np.tanh(slope * 10)  # 放大斜率以便观察

        return normalized_trend

    def _compute_embedding_quality(self, embeddings):
        """计算嵌入质量特征"""
        # 嵌入的L2范数分布
        norms = torch.norm(embeddings, p=2, dim=1)
        norm_mean = torch.mean(norms).item()
        norm_std = torch.std(norms).item()

        # 嵌入多样性（通过PCA近似）
        if embeddings.shape[0] > 10:
            # 计算协方差矩阵的特征值
            embeddings_np = embeddings.cpu().numpy() if hasattr(embeddings, 'cpu') else embeddings
            cov_matrix = np.cov(embeddings_np.T)
            eigenvalues = np.linalg.eigvalsh(cov_matrix)
            eigenvalues = eigenvalues[eigenvalues > 0]

            if len(eigenvalues) > 0:
                # 有效维度：特征值之和的平方 / 特征值平方和
                sum_eig = np.sum(eigenvalues)
                sum_sq_eig = np.sum(eigenvalues ** 2)
                effective_dim = sum_eig ** 2 / (sum_sq_eig + 1e-8)
                diversity = effective_dim / len(eigenvalues)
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
            'n_pairs': latest['n_pairs'],
            'state_dim': latest['state_dim'],
            'total_pairs_in_history': len(self.history)
        }

        return stats