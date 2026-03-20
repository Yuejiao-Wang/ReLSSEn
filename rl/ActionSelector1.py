# ActionSelector.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
# from .DQN import DQNAgent
from .PPO import PPOAgent
import heapq


class AdaptiveStrategySelector:
    """自适应策略选择器 - 多粒度策略版本"""

    def __init__(self, state_dim=1049088, config=None):
        self.state_dim = state_dim
        self.config = config or {}

        # 训练阶段
        self.training_stage = 'early'
        self.training_progress = 0.0

        # 创建DQN智能体 - 使用合理的动作空间
        # 状态维度：614700维（300对 × 2049维/对）
        # 动作空间：8个离散动作（对应8种策略模式）
        # self.dqn_agent = DQNAgent(state_dim, action_dim=20, config=self.config)
        self.ppo_agent = PPOAgent(state_dim, action_dim=20, config=self.config)

        # 历史记录
        self.action_history = []
        self.reward_history = []
        self.group_selection_history = []

        # 相似度分组定义（20组）
        self.n_groups = 20
        self.select_n_groups = 10  # 选择前10组
        self.group_ranges = self._create_group_ranges()

        # 策略定义 - 8种预定义的多粒度策略
        self.strategy_definitions = self._create_strategy_definitions()

        # 组选择模式
        self.group_patterns = self._create_group_patterns()

        # 轨迹收集（用于PPO批量更新）
        self.trajectory = []
        self.trajectory_max_len = 20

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
        """创建8种策略定义"""
        strategies = {}

        # 策略0: 超简单模式（专注最简单负样本）
        strategies[0] = {
            'name': '超简单模式',
            'description': '专注最简单负样本（0-25%）',
            'ideal_hard_ratio': 0.1,
            'difficulty_bias': -1.0,  # 偏向简单
            'diversity': 0.3  # 多样性较低
        }

        # 策略1: 简单为主模式
        strategies[1] = {
            'name': '简单为主',
            'description': '主要选择简单负样本（0-40%）',
            'ideal_hard_ratio': 0.2,
            'difficulty_bias': -0.6,
            'diversity': 0.4
        }

        # 策略2: 偏简单模式
        strategies[2] = {
            'name': '偏简单',
            'description': '偏简单负样本（10-50%）',
            'ideal_hard_ratio': 0.3,
            'difficulty_bias': -0.3,
            'diversity': 0.5
        }

        # 策略3: 中等平衡模式
        strategies[3] = {
            'name': '中等平衡',
            'description': '平衡选择中等负样本（25-75%）',
            'ideal_hard_ratio': 0.5,
            'difficulty_bias': 0.0,
            'diversity': 0.7
        }

        # 策略4: 偏困难模式
        strategies[4] = {
            'name': '偏困难',
            'description': '偏困难负样本（40-90%）',
            'ideal_hard_ratio': 0.65,
            'difficulty_bias': 0.3,
            'diversity': 0.6
        }

        # 策略5: 困难为主模式
        strategies[5] = {
            'name': '困难为主',
            'description': '主要选择困难负样本（60-100%）',
            'ideal_hard_ratio': 0.8,
            'difficulty_bias': 0.6,
            'diversity': 0.5
        }

        # 策略6: 超困难模式
        strategies[6] = {
            'name': '超困难',
            'description': '专注最困难负样本（75-100%）',
            'ideal_hard_ratio': 0.9,
            'difficulty_bias': 1.0,
            'diversity': 0.3
        }

        # 策略7: 渐进混合模式
        strategies[7] = {
            'name': '渐进混合',
            'description': '从易到难渐进选择（全范围）',
            'ideal_hard_ratio': 0.5,
            'difficulty_bias': 0.0,
            'diversity': 1.0
        }

        return strategies

    def _create_group_patterns(self):
        """创建组选择模式"""
        patterns = {}

        # 模式0: 超简单 - 选择最简单的前10组
        patterns[0] = list(range(0, 10))

        # 模式1: 简单为主 - 选择简单组，少量中等组
        patterns[1] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 12]

        # 模式2: 偏简单 - 选择简单和中等组
        patterns[2] = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

        # 模式3: 中等平衡 - 选择中间范围的组
        patterns[3] = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]

        # 模式4: 偏困难 - 选择中等和困难组
        patterns[4] = [8, 9, 10, 11, 12, 13, 14, 15, 16, 17]

        # 模式5: 困难为主 - 选择困难组，少量中等组
        patterns[5] = [7, 11, 12, 13, 14, 15, 16, 17, 18, 19]

        # 模式6: 超困难 - 选择最困难的前10组
        patterns[6] = list(range(10, 20))

        # 模式7: 渐进混合 - 从易到难均匀选择
        patterns[7] = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]

        return patterns

    def update_training_stage(self, progress):
        """更新训练阶段"""
        self.training_progress = progress
        if progress < 0.3:
            self.training_stage = 'early'
        elif progress < 0.7:
            self.training_stage = 'middle'
        else:
            self.training_stage = 'late'

        return self.training_stage

    def _adjust_ppo_params(self):
        """根据训练阶段调整PPO参数"""
        if self.training_stage == 'early':
            # 早期：鼓励探索
            self.ppo_agent.entropy_coef = 0.02
            self.ppo_agent.clip_epsilon = 0.3
        elif self.training_stage == 'middle':
            # 中期：平衡探索和利用
            self.ppo_agent.entropy_coef = 0.01
            self.ppo_agent.clip_epsilon = 0.2
        else:
            # 后期：偏向利用
            self.ppo_agent.entropy_coef = 0.005
            self.ppo_agent.clip_epsilon = 0.1

    def select_action(self, state_vector):
        """选择动作和相似度组"""
        # DQN选择动作
        # action, q_values, dqn_action_info = self.dqn_agent.select_action(state_vector, training=True)
        action, log_prob, value, probs, ppo_action_info = self.ppo_agent.select_action(state_vector, training=True)

        # 确保动作在有效范围内
        action = action % 8

        # 获取选择的组
        selected_groups = self.group_patterns[action]

        # 获取策略定义
        strategy_def = self.strategy_definitions[action]

        # # 计算动作概率
        # q_values_tensor = torch.FloatTensor(dqn_action_info['q_values'])
        # action_probs = torch.softmax(q_values_tensor / 1.0, dim=0)
        # action_prob = action_probs[action].item()

        # 计算组统计
        selected_group_stats = []
        for group_idx in selected_groups:
            if group_idx < len(self.group_ranges):
                group_info = self.group_ranges[group_idx]
                selected_group_stats.append({
                    'id': group_idx,
                    'name': group_info['name'],
                    'range': group_info['range'],
                    'difficulty': group_info['difficulty']
                })

        # 计算当前选择的难度比例
        hard_ratio = len([g for g in selected_groups if g >= 12]) / self.select_n_groups  # 中等以上算困难

        # 记录
        self.action_history.append(action)
        self.group_selection_history.append(selected_groups.copy())

        # 动作信息
        action_info = {
            'action': action,
            # 'action_prob': action_prob,
            # 'q_values': dqn_action_info['q_values'],
            # 'action_type': dqn_action_info['action_type'],
            # 'epsilon': dqn_action_info['epsilon'],
            'log_prob': log_prob,
            'value': value,
            'prob_distribution': probs.tolist(),

            # 策略信息
            'strategy_name': strategy_def['name'],
            # 'strategy_description': strategy_def['description'],
            'ideal_hard_ratio': strategy_def['ideal_hard_ratio'],
            # 'difficulty_bias': strategy_def['difficulty_bias'],
            # 'diversity': strategy_def['diversity'],

            # 组选择信息
            'selected_groups': selected_groups,
            'selected_group_stats': selected_group_stats,
            'n_selected_groups': len(selected_groups),
            'hard_ratio': hard_ratio,  # 实际选择的困难比例

            # 训练信息
            'training_stage': self.training_stage,
            'training_progress': self.training_progress,

            # PPO特有信息
            'ppo_probs': ppo_action_info['probs'],
            'ppo_action_name': ppo_action_info['action_name']
        }

        return action, selected_groups, action_info

    def update(self, state, action, reward, next_state, done=False):
        """更新策略 - PPO版本"""
        # 获取动作的log概率（需要重新计算，因为select_action时已经计算了）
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

    def update_from_trajectory(self, trajectory):
        """使用轨迹数据更新PPO"""
        if not trajectory:
            return None

        print(f"使用轨迹数据更新PPO: {len(trajectory)}条经验")

        # 提取轨迹数据
        states = [t['state'] for t in trajectory]
        actions = [t['action'] for t in trajectory]
        log_probs = [t['log_prob'] for t in trajectory]
        values = [t['value'] for t in trajectory]
        rewards = [t['reward'] for t in trajectory]
        next_states = [t['next_state'] for t in trajectory]
        dones = [t['done'] for t in trajectory]

        # 批量存储经验
        for i in range(len(states)):
            self.ppo_agent.store_experience(
                state=states[i],
                action=actions[i],
                log_prob=log_probs[i],
                value=values[i],
                reward=rewards[i],
                next_state=next_states[i],
                done=dones[i]
            )

        # 执行PPO更新
        loss_info = self.ppo_agent.update(
            states=states,
            actions=actions,
            log_probs=log_probs,
            values=values,
            rewards=rewards,
            next_states=next_states,
            dones=dones
        )

        return loss_info

    def analyze_similarity_distribution(self, similarity_scores):
        """分析相似度分布，用于调试"""
        if similarity_scores is None:
            return None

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

        # 计算统计
        total_count = np.sum(group_counts)
        if total_count > 0:
            group_means = np.where(group_counts > 0, group_means / group_counts, 0)

            # 计算总体困难比例（中等以上）
            hard_count = np.sum(group_counts[12:])  # 60%以上算困难
            overall_hard_ratio = hard_count / total_count if total_count > 0 else 0

            distribution = []
            for i in range(self.n_groups):
                if group_counts[i] > 0:
                    distribution.append({
                        'group': i,
                        'name': self.group_ranges[i]['name'],
                        'count': int(group_counts[i]),
                        'percentage': group_counts[i] / total_count * 100,
                        'mean_similarity': float(group_means[i])
                    })

            return {
                'distribution': distribution,
                'total_samples': int(total_count),
                'overall_hard_ratio': float(overall_hard_ratio),
                'mean_similarity': float(np.mean(scores[scores >= 0]) if len(scores[scores >= 0]) > 0 else 0),
                'std_similarity': float(np.std(scores[scores >= 0]) if len(scores[scores >= 0]) > 0 else 0)
            }

        return None

    def get_adaptive_groups(self, current_similarity_dist=None, training_stage=None):
        """获取自适应组选择（考虑当前相似度分布）"""
        if training_stage is None:
            training_stage = self.training_stage

        # 如果有当前相似度分布信息，可以动态调整
        if current_similarity_dist and 'overall_hard_ratio' in current_similarity_dist:
            overall_hard_ratio = current_similarity_dist['overall_hard_ratio']

            # 根据总体困难比例选择策略
            if overall_hard_ratio < 0.2:
                # 如果整体很简单，选择更困难的策略
                action = min(7, int(overall_hard_ratio * 10) + 3)
            elif overall_hard_ratio > 0.8:
                # 如果整体很困难，选择更简单的策略
                action = max(0, int((1 - overall_hard_ratio) * 10))
            else:
                # 中等情况，根据训练阶段选择
                if training_stage == 'early':
                    action = 2  # 偏简单
                elif training_stage == 'middle':
                    action = 3  # 中等平衡
                else:
                    action = 4  # 偏困难
        else:
            # 没有分布信息，根据训练阶段选择
            if training_stage == 'early':
                action = 1  # 简单为主
            elif training_stage == 'middle':
                action = 3  # 中等平衡
            else:
                action = 5  # 困难为主

        return self.group_patterns[action % 8], action

    # def update(self, state, action, reward, next_state, done=False):
    #     """更新策略"""
    #     loss = self.dqn_agent.update(state, action, reward, next_state, done)
    #     self.reward_history.append(reward)
    #     return loss

    def get_strategy_definition(self, action=None):
        """获取策略定义"""
        if action is not None:
            action = action % 8
            return self.strategy_definitions.get(action)

        return self.strategy_definitions

    # def get_action_stats(self):
    #     """获取动作统计"""
    #     if not self.action_history:
    #         return None
    #
    #     actions = np.array(self.action_history)
    #     rewards = np.array(self.reward_history) if self.reward_history else np.array([])
    #
    #     stats = {}
    #     total_steps = len(actions)
    #
    #     # 策略统计
    #     strategy_stats = {}
    #     for action_idx in range(8):
    #         mask = actions == action_idx
    #         action_count = np.sum(mask)
    #
    #         if action_count > 0:
    #             action_def = self.strategy_definitions[action_idx]
    #
    #             strategy_stat = {
    #                 'name': action_def['name'],
    #                 'description': action_def['description'],
    #                 'count': int(action_count),
    #                 'percentage': action_count / total_steps * 100,
    #                 'ideal_hard_ratio': action_def['ideal_hard_ratio']
    #             }
    #
    #             if len(rewards) > 0 and len(rewards) == total_steps:
    #                 action_rewards = rewards[mask]
    #                 strategy_stat['avg_reward'] = float(np.mean(action_rewards))
    #                 strategy_stat['std_reward'] = float(np.std(action_rewards))
    #
    #             strategy_stats[action_idx] = strategy_stat
    #
    #     stats['strategy_distribution'] = strategy_stats
    #
    #     # 组选择统计
    #     if self.group_selection_history:
    #         all_selected_groups = []
    #         for groups in self.group_selection_history:
    #             all_selected_groups.extend(groups)
    #
    #         if all_selected_groups:
    #             unique_groups, group_counts = np.unique(all_selected_groups, return_counts=True)
    #
    #             group_stats = []
    #             total_group_selections = len(all_selected_groups)
    #
    #             for group, count in zip(unique_groups, group_counts):
    #                 if group < len(self.group_ranges):
    #                     group_info = self.group_ranges[group]
    #                     group_stats.append({
    #                         'group': int(group),
    #                         'name': group_info['name'],
    #                         'difficulty': group_info['difficulty'],
    #                         'count': int(count),
    #                         'percentage': count / total_group_selections * 100
    #                     })
    #
    #             # 按选择频率排序
    #             group_stats.sort(key=lambda x: x['count'], reverse=True)
    #             stats['group_selection'] = group_stats
    #
    #             # 计算平均困难比例
    #             hard_groups = [g for g in all_selected_groups if g >= 12]  # 60%以上
    #             stats['avg_hard_ratio'] = len(hard_groups) / total_group_selections if total_group_selections > 0 else 0
    #
    #     # 训练阶段分析
    #     stats['training_stage_analysis'] = self._analyze_stage_performance()
    #
    #     # 总体统计
    #     dqn_stats = self.dqn_agent.get_stats()
    #     stats['overall'] = {
    #         'total_steps': total_steps,
    #         'training_stage': self.training_stage,
    #         'training_progress': self.training_progress,
    #         'avg_reward': float(np.mean(rewards)) if len(rewards) > 0 else 0,
    #         'std_reward': float(np.std(rewards)) if len(rewards) > 0 else 0,
    #         'n_unique_strategies': len(np.unique(actions))
    #     }
    #
    #     stats['dqn'] = dqn_stats
    #
    #     return stats
    # ActionSelector.py - 修改get_action_stats方法

    #PPO#
    def get_action_stats(self):
        """获取动作统计"""
        if not self.action_history:
            return None

        actions = np.array(self.action_history)
        rewards = np.array(self.reward_history) if self.reward_history else np.array([])

        stats = {}
        total_steps = len(actions)

        # 策略统计
        strategy_stats = {}
        for action_idx in range(8):  # 8个策略
            mask = actions == action_idx
            action_count = np.sum(mask)

            if action_count > 0:
                action_def = self.strategy_definitions[action_idx]

                strategy_stat = {
                    'name': action_def['name'],
                    'count': int(action_count),
                    'percentage': action_count / total_steps * 100,
                    'ideal_hard_ratio': action_def['ideal_hard_ratio']
                }

                if len(rewards) > 0 and len(rewards) == total_steps:
                    # 计算该动作的平均奖励
                    action_mask = actions == action_idx
                    if np.sum(action_mask) > 0:
                        action_rewards = rewards[action_mask]
                        strategy_stat['avg_reward'] = float(np.mean(action_rewards))
                        strategy_stat['std_reward'] = float(np.std(action_rewards))

                strategy_stats[action_idx] = strategy_stat

        stats['strategy_distribution'] = strategy_stats

        # 组选择统计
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
                        group_stats.append({
                            'group': int(group),
                            'name': group_info['name'],
                            'difficulty': group_info['difficulty'],
                            'count': int(count),
                            'percentage': count / total_group_selections * 100
                        })

                # 按选择频率排序
                group_stats.sort(key=lambda x: x['count'], reverse=True)
                stats['group_selection'] = group_stats

                # 计算平均困难比例
                hard_groups = [g for g in all_selected_groups if g >= 12]  # 60%以上
                stats['avg_hard_ratio'] = len(hard_groups) / total_group_selections if total_group_selections > 0 else 0

        # 训练阶段分析
        stats['training_stage_analysis'] = self._analyze_stage_performance()

        # 总体统计
        # 修改这里：使用ppo_agent而不是dqn_agent
        ppo_stats = self.ppo_agent.get_stats() if hasattr(self, 'ppo_agent') else {}

        stats['overall'] = {
            'total_steps': total_steps,
            'training_stage': self.training_stage,
            'training_progress': self.training_progress,
            'avg_reward': float(np.mean(rewards)) if len(rewards) > 0 else 0,
            'std_reward': float(np.std(rewards)) if len(rewards) > 0 else 0,
            'n_unique_strategies': len(np.unique(actions))
        }

        # 修改这里：使用ppo而不是dqn
        stats['ppo'] = ppo_stats

        # 添加PPO特有的统计信息
        if hasattr(self.ppo_agent, 'analyze_policy_distribution'):
            policy_stats = self.ppo_agent.analyze_policy_distribution()
            if policy_stats:
                stats['policy_analysis'] = policy_stats

        return stats

    def _analyze_stage_performance(self):
        """分析不同训练阶段的性能"""
        if len(self.action_history) < 50:
            return {}

        # 将历史分成三个阶段
        early_cutoff = int(len(self.action_history) * 0.3)
        middle_cutoff = int(len(self.action_history) * 0.7)

        early_actions = self.action_history[:early_cutoff]
        middle_actions = self.action_history[early_cutoff:middle_cutoff]
        late_actions = self.action_history[middle_cutoff:]

        early_rewards = self.reward_history[:early_cutoff] if len(self.reward_history) >= early_cutoff else []
        middle_rewards = self.reward_history[early_cutoff:middle_cutoff] if len(
            self.reward_history) >= middle_cutoff else []
        late_rewards = self.reward_history[middle_cutoff:] if len(self.reward_history) >= middle_cutoff else []

        def analyze_stage(actions, rewards, stage_name):
            if not actions:
                return {}

            # 最常用策略
            unique_actions, counts = np.unique(actions, return_counts=True)
            top_idx = np.argmax(counts)
            top_action = unique_actions[top_idx]
            top_strategy = self.strategy_definitions.get(top_action % 8, {})

            analysis = {
                'stage': stage_name,
                'total_steps': len(actions),
                'top_strategy': top_strategy.get('name', 'Unknown'),
                'top_strategy_usage': float(counts[top_idx] / len(actions) * 100),
                'strategy_diversity': len(unique_actions) / 8.0  # 使用了多少种策略
            }

            # 奖励统计
            if rewards and len(rewards) == len(actions):
                analysis['avg_reward'] = float(np.mean(rewards))
                analysis['std_reward'] = float(np.std(rewards))

            return analysis

        return {
            'early': analyze_stage(early_actions, early_rewards, 'early'),
            'middle': analyze_stage(middle_actions, middle_rewards, 'middle'),
            'late': analyze_stage(late_actions, late_rewards, 'late')
        }

    def save_model(self, path):
        """保存模型"""
        self.dqn_agent.save(path)

        # 保存组选择历史（用于分析）
        if self.group_selection_history:
            np.save(f"{path}_group_history.npy", np.array(self.group_selection_history, dtype=object))

    def load_model(self, path):
        """加载模型"""
        self.dqn_agent.load(path)

        # 尝试加载组选择历史
        try:
            group_history = np.load(f"{path}_group_history.npy", allow_pickle=True)
            self.group_selection_history = group_history.tolist()
        except:
            self.group_selection_history = []

    def print_strategy_info(self, action_idx=None):
        """打印策略信息"""
        if action_idx is not None:
            action_idx = action_idx % 8
            strategy = self.strategy_definitions[action_idx]
            groups = self.group_patterns[action_idx]

            print(f"\n=== 策略 {action_idx}: {strategy['name']} ===")
            print(f"描述: {strategy['description']}")
            print(f"理想困难比例: {strategy['ideal_hard_ratio']:.2f}")
            print(f"选择的组: {groups}")
            print("组详情:")
            for g in groups:
                group_info = self.group_ranges[g]
                print(f"  组{g}: {group_info['name']} ({group_info['difficulty']})")
        else:
            print("\n=== 所有可用策略 ===")
            for i in range(8):
                strategy = self.strategy_definitions[i]
                print(f"{i}. {strategy['name']}: {strategy['description']}")