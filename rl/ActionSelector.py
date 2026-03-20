# ActionSelector.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from .PPO import PPOAgent
import heapq


class AdaptiveStrategySelector:
    """自适应策略选择器 - 连续策略空间，选择相似度最高的前10组"""

    def __init__(self, state_dim=9, config=None):  # 9维状态
        self.state_dim = state_dim
        self.config = config or {}

        # 训练阶段
        self.training_stage = 'early'
        self.training_progress = 0.0

        # 创建PPO智能体 - 连续动作空间
        # 输出20个值，表示选择每个组的倾向性
        self.ppo_agent = PPOAgent(state_dim, action_dim=20, config=self.config)

        # 历史记录
        self.action_history = []
        self.reward_history = []
        self.group_selection_history = []
        self.group_scores_history = []  # 记录每组的选择分数

        # 相似度分组定义（20组，每5%一个区间）
        self.n_groups = 20
        self.select_n_groups = 10  # 选择前10组
        self.group_ranges = self._create_group_ranges()

        # 策略定义 - 连续策略，不需要预定义模式
        self.strategy_definitions = self._create_strategy_definitions()

    def _create_group_ranges(self):
        """创建20个相似度分组，每5%一个区间"""
        ranges = []
        for i in range(self.n_groups):
            lower = i * 0.05
            upper = (i + 1) * 0.05
            ranges.append({
                'id': i,
                'range': (lower, upper),
                'name': f'{(lower * 100):.0f}%~{(upper * 100):.0f}%',
                'center': (lower + upper) / 2.0,  # 区间中心值
                'difficulty': self._get_difficulty_level(i)
            })
        return ranges

    def _get_difficulty_level(self, group_idx):
        """获取组难度级别"""
        if group_idx < 4:  # 0-20%
            return '超简单'
        elif group_idx < 8:  # 20-40%
            return '简单'
        elif group_idx < 12:  # 40-60%
            return '中等'
        elif group_idx < 16:  # 60-80%
            return '困难'
        else:  # 80-100%
            return '超困难'

    def _create_strategy_definitions(self):
        """创建策略定义 - 连续策略空间，不需要预定义模式"""
        # 在连续策略空间中，每个动作输出20个值，表示选择每组的倾向性
        strategies = {}

        # 定义一些典型策略模式（用于解释）
        strategies['continuous'] = {
            'name': '连续策略',
            'description': '输出20个连续值，选择值最大的前10组',
            'type': 'continuous'
        }

        return strategies

    def update_training_stage(self, progress):
        """更新训练阶段"""
        self.training_progress = progress
        if progress < 0.3:
            self.training_stage = 'early'
        elif progress < 0.7:
            self.training_stage = 'middle'
        else:
            self.training_stage = 'late'

        # 根据训练阶段调整PPO参数
        self._adjust_ppo_params()

        return self.training_stage

    def _adjust_ppo_params(self):
        """根据训练阶段调整PPO参数"""
        if self.training_stage == 'early':
            # 早期：鼓励探索不同组组合
            self.ppo_agent.entropy_coef = 0.02
            self.ppo_agent.clip_epsilon = 0.3
        elif self.training_stage == 'middle':
            # 中期：平衡探索和利用
            self.ppo_agent.entropy_coef = 0.01
            self.ppo_agent.clip_epsilon = 0.2
        else:
            # 后期：偏向利用已知好模式
            self.ppo_agent.entropy_coef = 0.005
            self.ppo_agent.clip_epsilon = 0.1

    def select_action(self, state_vector, similarity_scores=None):
        """选择动作 - 连续策略空间，选择相似度最高的前10组"""
        # print(f"\n=== PPO连续策略选择 ===")
        # print(f"训练阶段: {self.training_stage}, 进度: {self.training_progress:.2%}")

        # PPO选择动作 - 现在输出20个连续值
        action, log_prob, value, probs, ppo_action_info = self.ppo_agent.select_action(state_vector, training=True)

        # action现在是20维数组（每个组的倾向性分数）
        # 但PPO的select_action返回的是离散动作，需要修改PPO以支持连续动作

        # 临时解决方案：使用probs作为选择分数
        if isinstance(probs, np.ndarray) and len(probs) == 20:
            group_scores = probs
        elif isinstance(action, (list, np.ndarray)) and len(action) == 20:
            group_scores = np.array(action)
        else:
            # 如果PPO返回的是离散动作索引，生成随机分数
            print(
                f"警告: PPO返回的不是20维分数，使用随机分数。action类型: {type(action)}, 长度: {len(action) if hasattr(action, '__len__') else '无'}")
            group_scores = np.random.rand(20)

        # print(f"组选择分数 (前10个): {group_scores[:10]}")
        # print(f"组选择分数范围: [{group_scores.min():.8f}, {group_scores.max():.8f}]")

        # 选择分数最高的前10个组
        selected_group_indices = np.argsort(group_scores)[-self.select_n_groups:][::-1]  # 降序
        selected_groups = selected_group_indices.tolist()

        # print(f"选择的组 (按分数排序): {selected_groups}")

        # 计算选择的组统计
        selected_group_stats = []
        selected_group_scores = []

        for group_idx in selected_groups:
            if group_idx < len(self.group_ranges):
                group_info = self.group_ranges[group_idx]
                score = group_scores[group_idx]

                selected_group_stats.append({
                    'id': group_idx,
                    'name': group_info['name'],
                    'range': group_info['range'],
                    'center': group_info['center'],
                    'difficulty': group_info['difficulty'],
                    'score': float(score)
                })
                selected_group_scores.append(score)

        # 计算当前选择的难度比例
        hard_ratio = len([g for g in selected_groups if g >= 12]) / self.select_n_groups

        # 计算选择的组的平均相似度中心值
        if selected_group_stats:
            avg_center = np.mean([g['center'] for g in selected_group_stats])
        else:
            avg_center = 0.5

        # 记录
        self.action_history.append(group_scores.copy() if isinstance(group_scores, np.ndarray) else group_scores)
        self.group_selection_history.append(selected_groups.copy())
        self.group_scores_history.append(group_scores.copy() if isinstance(group_scores, np.ndarray) else group_scores)

        # 动作信息
        action_info = {
            'action_type': 'continuous',
            'group_scores': group_scores.tolist() if isinstance(group_scores, np.ndarray) else group_scores,

            # 组选择信息
            'selected_groups': selected_groups,
            'selected_group_stats': selected_group_stats,
            'selected_group_scores': selected_group_scores,
            'n_selected_groups': len(selected_groups),
            'hard_ratio': hard_ratio,
            'avg_selected_center': avg_center,

            # 训练信息
            'training_stage': self.training_stage,
            'training_progress': self.training_progress,

            # PPO信息
            'log_prob': log_prob,
            'value': value,
            'ppo_probs': ppo_action_info.get('probs', []),
            'ppo_action_name': ppo_action_info.get('action_name', 'continuous')
        }

        # print(f"选择的组详细信息:")
        # for stat in selected_group_stats[:5]:  # 只显示前5个
        #     print(f"  组{stat['id']}: {stat['name']} ({stat['difficulty']}), 分数: {stat['score']:.3f}")
        #
        # if len(selected_group_stats) > 5:
        #     print(f"  ... 还有{len(selected_group_stats) - 5}个组")
        #
        # print(f"平均选择中心值: {avg_center:.3f}, 困难比例: {hard_ratio:.2%}")
        # print("=" * 50)

        # 为了兼容性，返回第一个选择的组作为"动作"
        action_idx = selected_groups[0] if selected_groups else 0

        return action_idx, selected_groups, action_info

    def get_group_selection_for_similarities(self, similarity_scores):
        """根据相似度分数直接选择组（用于调试）"""
        if similarity_scores is None:
            # 如果没有相似度分数，返回默认组
            default_groups = list(range(10, 20))[:self.select_n_groups]  # 默认选择困难组
            return default_groups, {'error': 'No similarity scores'}

        # 将相似度分数分到20个组
        scores = np.array(similarity_scores).flatten()

        # 分到20个组
        group_counts = np.zeros(self.n_groups)
        group_means = np.zeros(self.n_groups)

        for score in scores:
            if not (0 <= score <= 1):
                continue

            group_idx = min(int(score * self.n_groups), self.n_groups - 1)
            group_counts[group_idx] += 1
            group_means[group_idx] += score

        # 计算每组平均相似度
        for i in range(self.n_groups):
            if group_counts[i] > 0:
                group_means[i] /= group_counts[i]

        # 使用平均相似度作为选择分数
        group_scores = group_means

        # 选择平均相似度最高的前10组
        selected_indices = np.argsort(group_scores)[-self.select_n_groups:][::-1]

        selected_groups = selected_indices.tolist()

        # 构建动作信息
        action_info = {
            'method': 'similarity_based',
            'group_scores': group_scores.tolist(),
            'selected_groups': selected_groups,
            'group_means': group_means.tolist(),
            'group_counts': group_counts.tolist()
        }

        return selected_groups, action_info

    def update(self, state, action, reward, next_state, done=False):
        """更新策略"""
        # 获取动作的log概率
        _, log_prob, value, _, _ = self.ppo_agent.select_action(state, training=True)

        # 存储经验到PPO智能体
        self.ppo_agent.store_experience(state, action, log_prob, value, reward, next_state, done)

        # 记录奖励
        self.reward_history.append(reward)

        # 如果经验缓冲区足够大，进行PPO更新
        if len(self.ppo_agent.memory) >= self.ppo_agent.batch_size:
            loss_info = self.ppo_agent.update()
            return loss_info

        return {'reward': reward, 'memory_size': len(self.ppo_agent.memory)}

    def get_strategy_definition(self, action=None):
        """获取策略定义"""
        if action is not None:
            # 对于连续策略，返回通用定义
            return {
                'name': f'连续策略-{action}',
                'description': '连续值选择策略',
                'type': 'continuous'
            }

        return self.strategy_definitions

    def get_action_stats(self):
        """获取动作统计"""
        if not self.action_history:
            return None

        # 对于连续策略，分析组选择模式
        stats = {}

        if self.group_selection_history:
            all_selected_groups = []
            for groups in self.group_selection_history:
                all_selected_groups.extend(groups)

            if all_selected_groups:
                unique_groups, group_counts = np.unique(all_selected_groups, return_counts=True)

                group_stats = []
                total_group_selections = len(all_selected_groups)

                for group, count in zip(unique_groups, group_counts):
                    if group < len(self.group_ranges):
                        group_info = self.group_ranges[group]
                        percentage = count / total_group_selections * 100

                        group_stats.append({
                            'group': int(group),
                            'name': group_info['name'],
                            'difficulty': group_info['difficulty'],
                            'count': int(count),
                            'percentage': float(percentage)
                        })

                # 按选择频率排序
                group_stats.sort(key=lambda x: x['count'], reverse=True)
                stats['group_selection'] = group_stats

                # 计算平均困难比例
                hard_groups = [g for g in all_selected_groups if g >= 12]  # 60%以上
                stats['avg_hard_ratio'] = len(hard_groups) / total_group_selections if total_group_selections > 0 else 0

        # 如果有分数历史，分析分数分布
        if self.group_scores_history and len(self.group_scores_history) > 0:
            # 计算每组的历史平均分数
            all_scores = np.stack(self.group_scores_history)  # [n_steps, 20]
            avg_scores = np.mean(all_scores, axis=0)
            std_scores = np.std(all_scores, axis=0)

            score_stats = []
            for i in range(self.n_groups):
                if i < len(self.group_ranges):
                    group_info = self.group_ranges[i]
                    score_stats.append({
                        'group': i,
                        'name': group_info['name'],
                        'avg_score': float(avg_scores[i]),
                        'std_score': float(std_scores[i]),
                        'difficulty': group_info['difficulty']
                    })

            # 按平均分数排序
            score_stats.sort(key=lambda x: x['avg_score'], reverse=True)
            stats['group_score_distribution'] = score_stats

        # 总体统计
        ppo_stats = self.ppo_agent.get_stats() if hasattr(self, 'ppo_agent') else {}

        stats['overall'] = {
            'total_steps': len(self.action_history),
            'training_stage': self.training_stage,
            'training_progress': self.training_progress,
            'avg_reward': float(np.mean(self.reward_history)) if self.reward_history else 0,
            'std_reward': float(np.std(self.reward_history)) if self.reward_history else 0,
        }

        stats['ppo'] = ppo_stats

        return stats

    def print_strategy_analysis(self):
        """打印策略分析"""
        stats = self.get_action_stats()

        if not stats:
            print("无策略统计数据")
            return

        print("\n=== 连续策略分析 ===")
        print(f"训练阶段: {self.training_stage}")
        print(f"训练进度: {self.training_progress:.2%}")
        print(f"总步数: {stats['overall']['total_steps']}")
        print(f"平均奖励: {stats['overall']['avg_reward']:.4f}")

        if 'group_selection' in stats:
            print("\n组选择频率排名 (前10):")
            for i, g_stat in enumerate(stats['group_selection'][:10]):
                print(f"  {i + 1}. 组{g_stat['group']}: {g_stat['name']} ({g_stat['difficulty']}) - "
                      f"{g_stat['count']}次 ({g_stat['percentage']:.1f}%)")

        if 'group_score_distribution' in stats:
            print("\n组选择分数排名 (前10):")
            for i, s_stat in enumerate(stats['group_score_distribution'][:10]):
                print(f"  {i + 1}. 组{s_stat['group']}: {s_stat['name']} - "
                      f"平均分数: {s_stat['avg_score']:.3f} ± {s_stat['std_score']:.3f}")

        print("=" * 50)

    def save_model(self, path):
        """保存模型"""
        self.ppo_agent.save(f"{path}_ppo.pth")

        # 保存组选择历史（用于分析）
        if self.group_selection_history:
            np.save(f"{path}_group_history.npy", np.array(self.group_selection_history, dtype=object))

        if self.group_scores_history:
            np.save(f"{path}_group_scores.npy", np.array(self.group_scores_history, dtype=np.float32))

    def load_model(self, path):
        """加载模型"""
        self.ppo_agent.load(f"{path}_ppo.pth")

        # 尝试加载历史数据
        try:
            group_history = np.load(f"{path}_group_history.npy", allow_pickle=True)
            self.group_selection_history = group_history.tolist()
        except:
            self.group_selection_history = []

        try:
            group_scores = np.load(f"{path}_group_scores.npy", allow_pickle=True)
            self.group_scores_history = group_scores.tolist()
        except:
            self.group_scores_history = []