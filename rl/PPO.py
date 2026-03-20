# PPO.py
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
from collections import deque, namedtuple

# 定义PPO经验
PPOExperience = namedtuple('PPOExperience',
                           ['state', 'action', 'log_prob', 'value', 'reward', 'next_state', 'done'])


class PPOPolicyNetwork(nn.Module):
    """PPO策略网络 - 输出动作概率分布"""

    def __init__(self, state_dim=9, action_dim=20, hidden_dims=[64, 32]):
        super().__init__()

        # 共享特征提取层
        self.feature_layers = nn.Sequential(
            nn.Linear(state_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        # 策略头（输出logits）
        self.policy_head = nn.Linear(hidden_dims[1], action_dim)

        # 价值头
        self.value_head = nn.Linear(hidden_dims[1], 1)

        # 初始化
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        features = self.feature_layers(x)

        # 策略输出（未归一化的logits）
        logits = self.policy_head(features)

        # 值函数输出
        value = self.value_head(features)

        return logits, value

    def get_action_probs(self, x):
        """获取动作概率分布"""
        logits, value = self.forward(x)

        # 使用sigmoid转换为概率（0-1之间）
        probs = torch.sigmoid(logits)

        return probs, value


class PPOAgent:
    """PPO智能体 - 支持连续动作空间"""

    def __init__(self, state_dim=9, action_dim=20, config=None):
        self.state_dim = state_dim
        self.action_dim = action_dim

        # 配置参数
        self.config = config or {}
        self._init_config()

        # 设备
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # PPO网络
        self.policy_net = PPOPolicyNetwork(state_dim, action_dim, self.hidden_dims).to(self.device)
        self.old_policy_net = PPOPolicyNetwork(state_dim, action_dim, self.hidden_dims).to(self.device)
        self.old_policy_net.load_state_dict(self.policy_net.state_dict())

        # 优化器
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)

        # 经验缓冲区
        self.memory = deque(maxlen=self.memory_capacity)

        # 训练状态
        self.total_steps = 0
        self.epoch = 0

        print(f"创建连续动作PPO: 状态={state_dim}维, 动作={action_dim}维连续值")
        # 动作定义
        # self.action_definitions = self._create_action_definitions(action_dim)

    def _init_config(self):
        """初始化配置参数"""
        # PPO超参数
        self.gamma = self.config.get('gamma', 0.95)
        self.lr = self.config.get('lr', 3e-4)  # PPO常用学习率
        self.batch_size = self.config.get('batch_size', 64)
        self.memory_capacity = self.config.get('memory_capacity', 5000)
        self.ppo_epochs = self.config.get('ppo_epochs', 4)
        self.clip_epsilon = self.config.get('clip_epsilon', 0.2)
        self.value_coef = self.config.get('value_coef', 0.5)
        self.entropy_coef = self.config.get('entropy_coef', 0.01)
        self.hidden_dims = self.config.get('hidden_dims', [64, 32])
        self.gae_lambda = self.config.get('gae_lambda', 0.95)
        self.max_grad_norm = self.config.get('max_grad_norm', 0.5)

    def _create_action_definitions(self, action_dim):
        """根据动作维度创建动作定义"""
        if action_dim == 8:
            # 8动作定义（对应多粒度策略）
            return {
                0: {'name': '超简单模式', 'select_ratio': 0.3, 'ideal_hard_ratio': 0.1},
                1: {'name': '简单为主', 'select_ratio': 0.3, 'ideal_hard_ratio': 0.2},
                2: {'name': '偏简单模式', 'select_ratio': 0.3, 'ideal_hard_ratio': 0.3},
                3: {'name': '中等平衡', 'select_ratio': 0.3, 'ideal_hard_ratio': 0.5},
                4: {'name': '偏困难模式', 'select_ratio': 0.3, 'ideal_hard_ratio': 0.65},
                5: {'name': '困难为主', 'select_ratio': 0.3, 'ideal_hard_ratio': 0.8},
                6: {'name': '超困难模式', 'select_ratio': 0.3, 'ideal_hard_ratio': 0.9},
                7: {'name': '渐进混合', 'select_ratio': 0.3, 'ideal_hard_ratio': 0.5}
            }
        else:
            # 通用动作定义
            definitions = {}
            for i in range(action_dim):
                definitions[i] = {
                    'name': f'策略{i}',
                    'select_ratio': 0.3,
                    'ideal_hard_ratio': i / (action_dim - 1) if action_dim > 1 else 0.5
                }
            return definitions

    def normalize_state(self, state):
        """状态归一化"""
        if isinstance(state, np.ndarray):
            state_np = state
        elif isinstance(state, torch.Tensor):
            state_np = state.cpu().numpy()
        elif isinstance(state, list):
            state_np = np.array(state, dtype=np.float32)
        else:
            raise ValueError(f"不支持的状态类型: {type(state)}")

        # 确保是一维且长度正确
        state_np = state_np.flatten()

        # if len(state_np) != self.state_dim:
        #     print(f"警告: 状态维度不匹配! 期望{self.state_dim}维, 实际{len(state_np)}维")
        #     if len(state_np) > self.state_dim:
        #         state_np = state_np[:self.state_dim]
        #     else:
        #         padding = np.zeros(self.state_dim - len(state_np))
        #         state_np = np.concatenate([state_np, padding])

        return state_np

    def select_action(self, state, training=True):
        """选择动作"""
        # 归一化状态
        state_np = self.normalize_state(state)

        # 转换为tensor
        state_tensor = torch.FloatTensor(state_np).unsqueeze(0).to(self.device)

        # with torch.no_grad():
        #     # 获取动作概率分布和价值
        #     logits, value = self.policy_net(state_tensor)
        #     probs = F.softmax(logits, dim=-1)
        #
        #     if training:
        #         # 训练时按概率采样
        #         action_dist = torch.distributions.Categorical(probs)
        #         action = action_dist.sample()
        #         log_prob = action_dist.log_prob(action)
        #     else:
        #         # 评估时选择最高概率的动作
        #         action = torch.argmax(probs, dim=-1)
        #         log_prob = torch.log(probs[0, action])
        #
        # # 转换为numpy
        # action_np = action.item()
        # log_prob_np = log_prob.item()
        # value_np = value.item()
        # probs_np = probs.cpu().numpy().flatten()
        #
        # # 获取动作信息
        # action_def = self.action_definitions.get(action_np, {'name': f'策略{action_np}'})
        #
        # action_info = {
        #     'action': action_np,
        #     'action_name': action_def['name'],
        #     'log_prob': log_prob_np,
        #     'value': value_np,
        #     'probs': probs_np.tolist(),
        #     'state': state_np.tolist()
        # }

        """选择动作 - 返回20个连续值"""
        with torch.no_grad():
            # 获取动作logits和价值
            logits, value = self.policy_net(state_tensor)

            # 使用sigmoid转换为概率（0-1之间）
            probs = torch.sigmoid(logits)

            if training:
                # 训练时：添加噪声探索
                noise = torch.randn_like(probs) * 0.1
                action_values = probs + noise
                action_values = torch.clamp(action_values, 0, 1)
            else:
                # 评估时：直接使用概率
                action_values = probs

        # 转换为numpy
        action_np = action_values.squeeze(0).cpu().numpy()
        value_np = value.item()
        probs_np = probs.squeeze(0).cpu().numpy()

        # 对于连续动作，log_prob需要特殊处理
        # 这里简化处理，使用均匀分布的log_prob
        log_prob_np = np.mean(np.log(probs_np + 1e-8))

        action_info = {
            'action_values': action_np.tolist(),
            'log_prob': log_prob_np,
            'value': value_np,
            'probs': probs_np.tolist(),
            'action_type': 'continuous'
        }

        return action_np, log_prob_np, value_np, probs_np, action_info

    def store_experience(self, state, action, log_prob, value, reward, next_state, done):
        """存储PPO经验"""
        # 归一化状态
        state_np = self.normalize_state(state)
        next_state_np = self.normalize_state(next_state)

        experience = PPOExperience(
            state=state_np,
            action=action,
            log_prob=log_prob,
            value=value,
            reward=reward,
            next_state=next_state_np,
            done=done
        )
        self.memory.append(experience)

    def compute_gae(self, rewards, values, next_values, dones):
        """计算GAE（广义优势估计）"""
        advantages = []
        gae = 0

        # 反向计算
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = next_values[t]
            else:
                next_value = values[t + 1]

            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages.insert(0, gae)

        # 计算回报
        advantages = np.array(advantages)
        returns = advantages + values

        # 标准化优势函数
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        return advantages, returns

    def update(self, states=None, actions=None, log_probs=None, values=None,
               rewards=None, next_states=None, dones=None):
        """PPO更新 - 使用经验缓冲区中的数据"""
        if len(self.memory) < self.batch_size:
            return None

        print(f"PPO更新: 经验池大小={len(self.memory)}, 批次大小={self.batch_size}")

        # 从经验缓冲区提取数据
        if states is None:
            states = np.stack([exp.state for exp in self.memory])
            actions = np.array([exp.action for exp in self.memory])
            old_log_probs = np.array([exp.log_prob for exp in self.memory])
            values = np.array([exp.value for exp in self.memory])
            rewards = np.array([exp.reward for exp in self.memory])
            next_states = np.stack([exp.next_state for exp in self.memory])
            dones = np.array([exp.done for exp in self.memory])
        else:
            old_log_probs = log_probs

        # 计算GAE和回报
        advantages, returns = self.compute_gae(rewards, values, values, dones)

        # 转换为tensor
        states_tensor = torch.FloatTensor(states).to(self.device)
        actions_tensor = torch.LongTensor(actions).to(self.device)
        old_log_probs_tensor = torch.FloatTensor(old_log_probs).to(self.device)
        returns_tensor = torch.FloatTensor(returns).to(self.device)
        advantages_tensor = torch.FloatTensor(advantages).to(self.device)

        # 多轮PPO更新
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy_loss = 0

        for epoch in range(self.ppo_epochs):
            # 随机打乱
            indices = np.random.permutation(len(states))

            # 小批量更新
            for start in range(0, len(states), self.batch_size):
                end = start + self.batch_size
                batch_indices = indices[start:end]

                if len(batch_indices) == 0:
                    continue

                # 获取批次数据
                batch_states = states_tensor[batch_indices]
                batch_actions = actions_tensor[batch_indices]
                batch_old_log_probs = old_log_probs_tensor[batch_indices]
                batch_returns = returns_tensor[batch_indices]
                batch_advantages = advantages_tensor[batch_indices]

                # 获取新策略的logits和值
                logits, batch_values = self.policy_net(batch_states)
                new_probs = F.softmax(logits, dim=-1)

                # 计算新策略的log概率
                action_dist = torch.distributions.Categorical(new_probs)
                new_log_probs = action_dist.log_prob(batch_actions)

                # 计算概率比
                ratio = torch.exp(new_log_probs - batch_old_log_probs)

                # PPO-clip目标函数
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # 值函数损失（MSE）
                value_loss = F.mse_loss(batch_values.squeeze(), batch_returns)

                # 熵正则化（鼓励探索）
                entropy_loss = -action_dist.entropy().mean()

                # 总损失
                total_loss = (policy_loss +
                              self.value_coef * value_loss +
                              self.entropy_coef * entropy_loss)

                # 优化
                self.optimizer.zero_grad()
                total_loss.backward()

                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.max_grad_norm)

                self.optimizer.step()

                # 累加损失
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy_loss += entropy_loss.item()

        # 更新旧策略网络
        self.old_policy_net.load_state_dict(self.policy_net.state_dict())

        # 清空经验缓冲区
        self.memory.clear()

        # 更新步数
        self.total_steps += len(states)
        self.epoch += 1

        loss_info = {
            'policy_loss': total_policy_loss / self.ppo_epochs,
            'value_loss': total_value_loss / self.ppo_epochs,
            'entropy_loss': total_entropy_loss / self.ppo_epochs,
            'total_steps': self.total_steps,
            'epoch': self.epoch,
            'avg_reward': np.mean(rewards) if len(rewards) > 0 else 0
        }

        print(f"PPO更新完成: 策略损失={loss_info['policy_loss']:.4f}, "
              f"价值损失={loss_info['value_loss']:.4f}, "
              f"熵损失={loss_info['entropy_loss']:.4f}")

        return loss_info

    def update_from_experience(self, state, action, reward, next_state, done=False):
        """从单条经验更新 - 兼容原接口"""
        # 对于PPO，我们需要先收集经验，然后批量更新
        # 这里只是存储经验，不立即更新
        _, log_prob, value, _, _ = self.select_action(state, training=True)
        self.store_experience(state, action, log_prob, value, reward, next_state, done)

        # 如果经验缓冲区满了，进行更新
        if len(self.memory) >= self.memory_capacity:
            return self.update()

        return None

    def get_action_definition(self, action_idx):
        """获取动作定义"""
        return self.action_definitions.get(action_idx)

    def get_stats(self):
        """获取统计信息"""
        return {
            'total_steps': self.total_steps,
            'memory_size': len(self.memory),
            'epoch': self.epoch,
            'batch_size': self.batch_size,
            'action_dim': self.action_dim,
            'state_dim': self.state_dim,
            # PPO特有参数
            'clip_epsilon': self.clip_epsilon,
            'entropy_coef': self.entropy_coef,
            'value_coef': self.value_coef,
            'ppo_epochs': self.ppo_epochs,
            'gae_lambda': self.gae_lambda
        }

    def analyze_policy_distribution(self):
        """分析策略分布（用于调试）"""
        if len(self.memory) == 0:
            return None

        # 从经验中提取动作分布
        actions = [exp.action for exp in self.memory]
        unique_actions, action_counts = np.unique(actions, return_counts=True)

        stats = {
            'action_distribution': {},
            'total_samples': len(actions)
        }

        for action, count in zip(unique_actions, action_counts):
            percentage = count / len(actions) * 100
            action_def = self.get_action_definition(int(action))
            stats['action_distribution'][int(action)] = {
                'name': action_def['name'] if action_def else f'动作{action}',
                'count': int(count),
                'percentage': float(percentage)
            }

        # 分析奖励分布
        rewards = [exp.reward for exp in self.memory]
        if rewards:
            stats['reward_stats'] = {
                'mean': float(np.mean(rewards)),
                'std': float(np.std(rewards)),
                'min': float(np.min(rewards)),
                'max': float(np.max(rewards))
            }

        return stats

    def print_policy_info(self):
        """打印策略信息"""
        stats = self.get_stats()
        print(f"\n=== PPO策略信息 ===")
        print(f"总步数: {stats['total_steps']}")
        print(f"经验池大小: {stats['memory_size']}/{self.memory_capacity}")
        print(f"训练轮数: {stats['epoch']}")
        print(f"动作空间: {stats['action_dim']}个动作")
        print(f"状态空间: {stats['state_dim']}维")

        # 分析策略分布
        policy_stats = self.analyze_policy_distribution()
        if policy_stats and 'action_distribution' in policy_stats:
            print("\n动作分布:")
            for action_id, action_info in policy_stats['action_distribution'].items():
                print(f"  动作{action_id} ({action_info['name']}): "
                      f"{action_info['count']}次 ({action_info['percentage']:.1f}%)")

        print("=" * 50)

    def save(self, path):
        """保存模型"""
        torch.save({
            'policy_net_state_dict': self.policy_net.state_dict(),
            'old_policy_net_state_dict': self.old_policy_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'total_steps': self.total_steps,
            'epoch': self.epoch,
            'config': self.config,
            'action_dim': self.action_dim,
            'state_dim': self.state_dim,
            'action_definitions': self.action_definitions
        }, path)
        print(f"PPO模型已保存到: {path}")

    def load(self, path):
        """加载模型"""
        try:
            checkpoint = torch.load(path, map_location=self.device)

            # 加载网络参数
            self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
            self.old_policy_net.load_state_dict(checkpoint['old_policy_net_state_dict'])

            # 加载优化器状态
            if 'optimizer_state_dict' in checkpoint:
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

            # 加载训练状态
            self.total_steps = checkpoint.get('total_steps', 0)
            self.epoch = checkpoint.get('epoch', 0)

            # 加载动作定义
            if 'action_definitions' in checkpoint:
                self.action_definitions = checkpoint['action_definitions']

            print(f"PPO模型已从 {path} 加载")
            print(f"加载状态: 总步数={self.total_steps}, 训练轮数={self.epoch}")

        except Exception as e:
            print(f"加载模型失败: {e}")
            print("使用初始化的模型")

    def reset(self):
        """重置智能体"""
        self.memory.clear()
        self.total_steps = 0
        self.epoch = 0
        print("PPO智能体已重置")