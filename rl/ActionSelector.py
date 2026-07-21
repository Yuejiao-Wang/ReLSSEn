# ActionSelector.py
import numpy as np
from .PPO import PPOAgent
from .DPPO import DPPOAgent
from .CEC import CECAgent
from .ContextualBandit import ContextualBanditAgent
from .ContinuousThresholdBandit import ContinuousThresholdBanditAgent
from .ThresholdLinUCBBandit import ThresholdLinUCBBanditAgent
from .DQNAgent import DQNAgent, DoubleDQNAgent

PPO_LIKE_ALGOS = {'ppo', 'dppo', 'cec'}
DQN_LIKE_ALGOS = {'dqn', 'double_dqn'}
THRESHOLD_ALGOS = {'thresh_bandit', 'thresh_linucb'}


class AdaptiveStrategySelector:
    """自适应策略选择器 - 3档离散负样本挖掘策略（简单/中等/困难）"""

    STRATEGY_NAMES = {
        'easy': '简单负样本',
        'medium': '中等负样本',
        'hard': '困难负样本',
    }

    def __init__(self, state_dim=8, config=None, global_dim=16, pair_dim=0, num_pairs=0):
        self.state_dim = state_dim
        self.global_dim = global_dim
        self.pair_dim = pair_dim
        self.num_pairs = num_pairs
        self.config = config or {}
        self.algorithm = self.config.get('algorithm', 'bandit')
        self.training_stage = 'early'
        self.training_progress = 0.0
        self.k_per_anchor = self.config.get('k_per_anchor', 16)

        agent_config = dict(self.config)
        agent_config['global_dim'] = global_dim
        agent_config['pair_dim'] = pair_dim
        agent_config['num_pairs'] = num_pairs

        if self.algorithm == 'thresh_linucb':
            self.rl_agent = ThresholdLinUCBBanditAgent(state_dim, config=agent_config)
        elif self.algorithm == 'thresh_bandit':
            self.rl_agent = ContinuousThresholdBanditAgent(state_dim, config=agent_config)
        elif self.algorithm == 'linucb':
            agent_config['selection'] = 'ucb'
            self.rl_agent = ContextualBanditAgent(state_dim, action_dim=3, config=agent_config)
        elif self.algorithm == 'bandit':
            self.rl_agent = ContextualBanditAgent(state_dim, action_dim=3, config=agent_config)
        elif self.algorithm == 'dppo':
            self.rl_agent = DPPOAgent(state_dim, action_dim=3, config=agent_config)
        elif self.algorithm == 'cec':
            self.rl_agent = CECAgent(state_dim, action_dim=3, config=agent_config)
        elif self.algorithm == 'double_dqn':
            self.rl_agent = DoubleDQNAgent(state_dim, action_dim=3, config=agent_config)
        elif self.algorithm == 'dqn':
            self.rl_agent = DQNAgent(state_dim, action_dim=3, config=agent_config)
        else:
            self.rl_agent = PPOAgent(state_dim, action_dim=3, config=agent_config)

        self.action_history = []
        self.reward_history = []
        self.strategy_history = []
        self.strategy_reward_ema = {0: 0.0, 1: 0.0, 2: 0.0}
        self.strategy_reward_count = {0: 0, 1: 0, 2: 0}
        self._reward_beta = 0.85

    @property
    def ppo_agent(self):
        return self.rl_agent

    def update_training_stage(self, progress):
        self.training_progress = progress
        if progress < 0.3:
            self.training_stage = 'early'
        elif progress < 0.7:
            self.training_stage = 'middle'
        else:
            self.training_stage = 'late'

        if self.algorithm in ('bandit', 'linucb', 'thresh_bandit', 'thresh_linucb'):
            self._adjust_bandit_params()
        elif self.algorithm == 'dppo':
            self._adjust_dppo_params()
        elif self.algorithm == 'cec':
            self._adjust_cec_params()
        elif self.algorithm == 'ppo':
            self._adjust_ppo_params()
        elif self.algorithm in DQN_LIKE_ALGOS:
            self._adjust_dqn_params()
        return self.training_stage

    def _adjust_dqn_params(self):
        if self.training_stage == 'early':
            self.rl_agent.epsilon = max(self.rl_agent.epsilon, 0.5)
        elif self.training_stage == 'middle':
            self.rl_agent.epsilon = max(min(self.rl_agent.epsilon, 0.25), self.rl_agent.epsilon_end)
        else:
            self.rl_agent.epsilon = max(min(self.rl_agent.epsilon, 0.10), self.rl_agent.epsilon_end)

    def _adjust_ppo_params(self):
        if self.training_stage == 'early':
            self.rl_agent.entropy_coef = 0.02
            self.rl_agent.clip_epsilon = 0.3
        elif self.training_stage == 'middle':
            self.rl_agent.entropy_coef = 0.01
            self.rl_agent.clip_epsilon = 0.2
        else:
            self.rl_agent.entropy_coef = 0.005
            self.rl_agent.clip_epsilon = 0.1

    def _adjust_dppo_params(self):
        if self.training_stage == 'early':
            self.rl_agent.clip_epsilon = 0.3
            self.rl_agent.target_entropy = -0.9
        elif self.training_stage == 'middle':
            self.rl_agent.clip_epsilon = 0.2
            self.rl_agent.target_entropy = -1.0
        else:
            self.rl_agent.clip_epsilon = 0.12
            self.rl_agent.target_entropy = -1.05

    def _adjust_cec_params(self):
        if self.training_stage == 'early':
            self.rl_agent.beta_0 = self.config.get('beta_0_early', 0.7)
            self.rl_agent.q_bonus_coef = self.config.get('q_bonus_early', 0.45)
        elif self.training_stage == 'middle':
            self.rl_agent.beta_0 = self.config.get('beta_0', 0.5)
            self.rl_agent.q_bonus_coef = self.config.get('q_bonus_coef', 0.3)
        else:
            self.rl_agent.beta_0 = self.config.get('beta_0_late', 0.25)
            self.rl_agent.q_bonus_coef = self.config.get('q_bonus_late', 0.15)

    def _adjust_bandit_params(self):
        if self.algorithm in THRESHOLD_ALGOS and hasattr(self.rl_agent, 'set_training_progress'):
            self.rl_agent.set_training_progress(self.training_progress)
        elif self.algorithm in ('bandit', 'linucb') and hasattr(self.rl_agent, 'set_training_progress'):
            self.rl_agent.set_training_progress(self.training_progress)
        if self.training_stage == 'early':
            self.rl_agent.v_explore = self.config.get('v_explore_early', 0.35)
        elif self.training_stage == 'middle':
            self.rl_agent.v_explore = self.config.get('v_explore', 0.25)
        else:
            self.rl_agent.v_explore = self.config.get('v_explore_late', 0.15)

    def get_bandit_posterior(self, state_vector=None):
        if self.algorithm not in ('bandit', 'linucb', 'thresh_bandit', 'thresh_linucb'):
            return None
        if state_vector is not None and hasattr(self.rl_agent, 'get_posterior_probs'):
            return self.rl_agent.get_posterior_probs(state_vector)
        if hasattr(self.rl_agent, 'get_last_posterior_probs'):
            return self.rl_agent.get_last_posterior_probs()
        return None

    def _build_action_prior(self, state_vector):
        state = np.asarray(state_vector, dtype=np.float32).flatten()
        if len(state) < 15:
            return np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float32)

        if len(state) >= 24:
            prior_hard = float(state[23])
            prior_easy = float(np.clip(1.0 - prior_hard - 0.30, 0.10, 0.70))
            prior_medium = float(np.clip(1.0 - prior_easy - prior_hard, 0.10, 0.70))
            prior = np.array([prior_easy, prior_medium, prior_hard], dtype=np.float32)
            return prior / prior.sum()

        hard_ratio = state[6]
        margin = state[5]
        collapse_risk = state[14]
        progress = state[13]

        prior = np.array([0.25, 0.35, 0.40], dtype=np.float32)
        if collapse_risk > 0.55 or progress < 0.2:
            prior = np.array([0.55, 0.30, 0.15], dtype=np.float32)
        elif hard_ratio > 0.40 and margin > 0.20:
            prior = np.array([0.10, 0.25, 0.65], dtype=np.float32)
        elif hard_ratio < 0.20:
            prior = np.array([0.45, 0.40, 0.15], dtype=np.float32)
        elif margin < 0.15:
            prior = np.array([0.15, 0.35, 0.50], dtype=np.float32)
        return prior / prior.sum()

    def select_action(self, state_vector, similarity_scores=None):
        prior = self._build_action_prior(state_vector)
        prior_weight = max(0.10, 0.25 * (1.0 - self.training_progress))
        action_idx, log_prob, value, probs, agent_info = self.rl_agent.select_action(
            state_vector, training=True, action_prior=prior, prior_weight=prior_weight
        )
        strategy = agent_info['strategy']

        action_info = {
            'action': action_idx,
            'action_type': agent_info.get('action_type', 'discrete'),
            'strategy': strategy,
            'strategy_name': agent_info['action_name'],
            'k_per_anchor': self.k_per_anchor,
            'training_stage': self.training_stage,
            'training_progress': self.training_progress,
            'log_prob': log_prob,
            'value': value,
            'probs': probs.tolist() if isinstance(probs, np.ndarray) else probs,
        }
        if self.algorithm in THRESHOLD_ALGOS:
            action_info['threshold'] = float(agent_info['threshold'])
            action_info['arm_idx'] = int(agent_info.get('arm_idx', action_idx))

        self.action_history.append(action_idx)
        self.strategy_history.append(strategy)
        return action_idx, strategy, action_info

    def update(self, state, action_info, reward, next_state, done=False):
        if self.algorithm in ('bandit', 'linucb', 'thresh_bandit', 'thresh_linucb'):
            self.reward_history.append(reward)
            return self.rl_agent.update(state, action_info, reward, next_state, done)

        if self.algorithm in DQN_LIKE_ALGOS:
            action_idx = action_info['action']
            adjusted_reward = self._adjust_reward_baseline(action_idx, reward)
            self.reward_history.append(reward)
            return self.rl_agent.update(state, action_info, adjusted_reward, next_state, done)

        action_idx = action_info['action']
        adjusted_reward = self._adjust_reward_baseline(action_idx, reward)
        self.rl_agent.store_experience(
            state=state,
            action=action_idx,
            log_prob=action_info['log_prob'],
            value=action_info['value'],
            reward=adjusted_reward,
            next_state=next_state,
            done=done,
        )
        self.reward_history.append(reward)

        if len(self.rl_agent.memory) >= self.rl_agent.batch_size:
            return self.rl_agent.update()
        return {'reward': reward, 'memory_size': len(self.rl_agent.memory)}

    def _adjust_reward_baseline(self, action_idx, reward):
        count = self.strategy_reward_count[action_idx]
        if count == 0:
            baseline = reward
        else:
            baseline = self.strategy_reward_ema[action_idx]
        adjusted = reward - baseline
        self.strategy_reward_ema[action_idx] = (
            self._reward_beta * baseline + (1 - self._reward_beta) * reward
        )
        self.strategy_reward_count[action_idx] = count + 1
        return adjusted

    def get_action_stats(self):
        if not self.action_history:
            return None

        stats = {
            'overall': {
                'total_steps': len(self.action_history),
                'training_stage': self.training_stage,
                'training_progress': self.training_progress,
                'avg_reward': float(np.mean(self.reward_history)) if self.reward_history else 0.0,
                'std_reward': float(np.std(self.reward_history)) if self.reward_history else 0.0,
                'algorithm': self.algorithm,
            },
            'agent': self.rl_agent.get_stats(),
        }
        if self.algorithm in PPO_LIKE_ALGOS:
            stats['ppo'] = stats['agent']

        strategy_counts = {}
        for action_idx, strategy in zip(self.action_history, self.strategy_history):
            strategy_counts[strategy] = strategy_counts.get(strategy, 0) + 1

        total = len(self.action_history)
        stats['strategy_selection'] = [
            {
                'strategy': strategy,
                'name': self.STRATEGY_NAMES.get(strategy, strategy),
                'count': count,
                'percentage': count / total * 100,
            }
            for strategy, count in sorted(strategy_counts.items(), key=lambda x: -x[1])
        ]
        return stats

    def print_strategy_analysis(self):
        stats = self.get_action_stats()
        if not stats:
            print("无策略统计数据")
            return

        print("\n=== 负样本挖掘策略分析 ===")
        print(f"算法: {self.algorithm}")
        print(f"训练阶段: {self.training_stage}")
        print(f"训练进度: {self.training_progress:.2%}")
        print(f"总步数: {stats['overall']['total_steps']}")
        print(f"平均奖励: {stats['overall']['avg_reward']:.4f}")
        for item in stats.get('strategy_selection', []):
            print(f"  {item['name']}: {item['count']}次 ({item['percentage']:.1f}%)")
        print("=" * 50)

    def save_model(self, path):
        self.rl_agent.save(f"{path}_{self.algorithm}.pth")
        if self.strategy_history:
            np.save(f"{path}_strategy_history.npy", np.array(self.strategy_history, dtype=object))

    def load_model(self, path):
        self.rl_agent.load(f"{path}_{self.algorithm}.pth")
        try:
            self.strategy_history = np.load(f"{path}_strategy_history.npy", allow_pickle=True).tolist()
        except Exception:
            self.strategy_history = []
