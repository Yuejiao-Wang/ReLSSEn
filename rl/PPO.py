# PPO.py
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from collections import deque, namedtuple

PPOExperience = namedtuple(
    'PPOExperience',
    ['state', 'action', 'log_prob', 'value', 'reward', 'next_state', 'done']
)


class RunningMeanStd:
    def __init__(self, shape):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        batch_mean = x.mean(axis=0) if x.ndim > 1 else x
        batch_var = x.var(axis=0) if x.ndim > 1 else 0.0
        batch_count = x.shape[0] if x.ndim > 1 else 1

        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / total_count
        self.mean = new_mean
        self.var = m2 / total_count
        self.count = total_count

    def normalize(self, x):
        x = np.asarray(x, dtype=np.float32)
        return (x - self.mean.astype(np.float32)) / (np.sqrt(self.var).astype(np.float32) + 1e-8)


class AttentionPolicyNetwork(nn.Module):
    """全局统计 + top-K 完整 pair(2D+1) 经 cross-attention 降维"""

    def __init__(self, global_dim=16, pair_dim=1537, num_pairs=8, d_model=64,
                 action_dim=3, hidden_dims=(256, 128)):
        super().__init__()
        self.global_dim = global_dim
        self.pair_dim = pair_dim
        self.num_pairs = num_pairs
        self.d_model = d_model

        self.global_tower = nn.Sequential(
            nn.Linear(global_dim, hidden_dims[0] // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.pair_proj = nn.Sequential(
            nn.Linear(pair_dim, d_model),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.attn_query = nn.Linear(global_dim, d_model)
        self.attn_key = nn.Linear(d_model, d_model, bias=False)
        self.attn_value = nn.Linear(d_model, d_model, bias=False)
        merge_dim = hidden_dims[0] // 2 + d_model
        self.merge = nn.Sequential(
            nn.Linear(merge_dim, hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.policy_head = nn.Linear(hidden_dims[1], action_dim)
        self.value_head = nn.Linear(hidden_dims[1], 1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        global_x = x[:, :self.global_dim]
        pair_flat = x[:, self.global_dim:self.global_dim + self.num_pairs * self.pair_dim]
        pairs = pair_flat.view(-1, self.num_pairs, self.pair_dim)

        pair_emb = self.pair_proj(pairs)
        query = self.attn_query(global_x).unsqueeze(1)
        keys = self.attn_key(pair_emb)
        values = self.attn_value(pair_emb)
        scale = self.d_model ** 0.5
        attn_scores = torch.bmm(query, keys.transpose(1, 2)) / scale
        attn_weights = F.softmax(attn_scores, dim=-1)
        context = torch.bmm(attn_weights, values).squeeze(1)

        features = torch.cat([self.global_tower(global_x), context], dim=1)
        features = self.merge(features)
        return self.policy_head(features), self.value_head(features)


class HybridPolicyNetwork(nn.Module):
    """双塔策略网络：全局统计 + 最难负样本对 (2D+1)"""

    def __init__(self, global_dim=16, pair_dim=1537, action_dim=3, hidden_dims=(256, 128)):
        super().__init__()
        self.global_dim = global_dim
        self.pair_dim = pair_dim
        self.global_tower = nn.Sequential(
            nn.Linear(global_dim, hidden_dims[0] // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.pair_tower = nn.Sequential(
            nn.Linear(pair_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dims[0], hidden_dims[0] // 2),
            nn.ReLU(),
        )
        merge_dim = hidden_dims[0]
        self.merge = nn.Sequential(
            nn.Linear(merge_dim, hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.policy_head = nn.Linear(hidden_dims[1], action_dim)
        self.value_head = nn.Linear(hidden_dims[1], 1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        global_x = x[:, :self.global_dim]
        pair_x = x[:, self.global_dim:self.global_dim + self.pair_dim]
        features = torch.cat([self.global_tower(global_x), self.pair_tower(pair_x)], dim=1)
        features = self.merge(features)
        return self.policy_head(features), self.value_head(features)


class PPOPolicyNetwork(nn.Module):
    """PPO策略网络 - 离散动作 Categorical 分布"""

    def __init__(self, state_dim=8, action_dim=3, hidden_dims=(64, 32)):
        super().__init__()
        self.feature_layers = nn.Sequential(
            nn.Linear(state_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.policy_head = nn.Linear(hidden_dims[1], action_dim)
        self.value_head = nn.Linear(hidden_dims[1], 1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        features = self.feature_layers(x)
        logits = self.policy_head(features)
        value = self.value_head(features)
        return logits, value


class PPOAgent:
    """PPO智能体 - 离散动作空间（简单/中等/困难负样本挖掘）"""

    def __init__(self, state_dim=8, action_dim=3, config=None):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config or {}
        self._init_config()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.global_dim = self.config.get('global_dim', 16)
        self.pair_dim = self.config.get('pair_dim', 0)
        self.num_pairs = self.config.get('num_pairs', 8)
        self.use_attention = self.config.get('use_attention', False)
        self.use_hybrid = (
            not self.use_attention
            and self.pair_dim > 0
            and state_dim > self.global_dim
        )

        if self.use_attention:
            self.policy_net = AttentionPolicyNetwork(
                global_dim=self.global_dim,
                pair_dim=self.pair_dim,
                num_pairs=self.num_pairs,
                d_model=self.config.get('attn_dim', 64),
                action_dim=action_dim,
                hidden_dims=tuple(self.config.get('hidden_dims', [256, 128])),
            ).to(self.device)
            self.old_policy_net = AttentionPolicyNetwork(
                global_dim=self.global_dim,
                pair_dim=self.pair_dim,
                num_pairs=self.num_pairs,
                d_model=self.config.get('attn_dim', 64),
                action_dim=action_dim,
                hidden_dims=tuple(self.config.get('hidden_dims', [256, 128])),
            ).to(self.device)
        elif self.use_hybrid:
            self.policy_net = HybridPolicyNetwork(
                global_dim=self.global_dim,
                pair_dim=self.pair_dim,
                action_dim=action_dim,
                hidden_dims=tuple(self.config.get('hidden_dims', [256, 128])),
            ).to(self.device)
            self.old_policy_net = HybridPolicyNetwork(
                global_dim=self.global_dim,
                pair_dim=self.pair_dim,
                action_dim=action_dim,
                hidden_dims=tuple(self.config.get('hidden_dims', [256, 128])),
            ).to(self.device)
        else:
            self.policy_net = PPOPolicyNetwork(
                state_dim, action_dim, self.hidden_dims
            ).to(self.device)
            self.old_policy_net = PPOPolicyNetwork(
                state_dim, action_dim, self.hidden_dims
            ).to(self.device)
        self.old_policy_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        self.memory = deque(maxlen=self.memory_capacity)
        self.total_steps = 0
        self.epoch = 0
        self.state_rms = RunningMeanStd(state_dim)
        self.action_definitions = self._create_action_definitions(action_dim)
        net_type = 'attention' if self.use_attention else ('hybrid' if self.use_hybrid else 'mlp')
        print(
            f"创建离散动作PPO: 状态={state_dim}维({net_type}), "
            f"动作={action_dim}档挖掘策略"
        )

    def _init_config(self):
        self.gamma = self.config.get('gamma', 0.95)
        self.lr = self.config.get('lr', 3e-4)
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
        definitions = {
            0: {'name': '简单负样本', 'strategy': 'easy'},
            1: {'name': '中等负样本', 'strategy': 'medium'},
            2: {'name': '困难负样本', 'strategy': 'hard'},
        }
        if action_dim != 3:
            definitions = {
                i: {'name': f'策略{i}', 'strategy': 'medium'}
                for i in range(action_dim)
            }
        return definitions

    def normalize_state(self, state, update_stats=False):
        if isinstance(state, np.ndarray):
            state_np = state
        elif isinstance(state, torch.Tensor):
            state_np = state.detach().cpu().numpy()
        elif isinstance(state, list):
            state_np = np.array(state, dtype=np.float32)
        else:
            raise ValueError(f"不支持的状态类型: {type(state)}")
        state_np = state_np.flatten().astype(np.float32)
        if update_stats:
            self.state_rms.update(state_np)
        if self.state_rms.count > 20:
            return self.state_rms.normalize(state_np)
        return state_np

    def _evaluate_state_value(self, state):
        state_np = self.normalize_state(state)
        state_tensor = torch.FloatTensor(state_np).unsqueeze(0).to(self.device)
        with torch.no_grad():
            _, value = self.policy_net(state_tensor)
        return value.item()

    def select_action(self, state, training=True, action_prior=None, prior_weight=0.0):
        state_np = self.normalize_state(state)
        state_tensor = torch.FloatTensor(state_np).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits, value = self.policy_net(state_tensor)
            probs = F.softmax(logits, dim=-1)
            if action_prior is not None:
                prior = torch.FloatTensor(action_prior).to(self.device)
                prior = prior / prior.sum()
                probs = (1.0 - prior_weight) * probs + prior_weight * prior
                probs = probs / probs.sum()
            action_dist = torch.distributions.Categorical(probs)

            if training:
                action = action_dist.sample()
            else:
                action = torch.argmax(probs, dim=-1)

            log_prob = action_dist.log_prob(action)

        action_np = int(action.item())
        log_prob_np = float(log_prob.item())
        value_np = float(value.item())
        probs_np = probs.squeeze(0).cpu().numpy()
        action_def = self.action_definitions.get(action_np, {'name': f'策略{action_np}', 'strategy': 'medium'})

        action_info = {
            'action': action_np,
            'action_name': action_def['name'],
            'strategy': action_def['strategy'],
            'log_prob': log_prob_np,
            'value': value_np,
            'probs': probs_np.tolist(),
            'action_type': 'discrete',
        }
        return action_np, log_prob_np, value_np, probs_np, action_info

    def store_experience(self, state, action, log_prob, value, reward, next_state, done):
        experience = PPOExperience(
            state=self.normalize_state(state, update_stats=True),
            action=int(action),
            log_prob=float(log_prob),
            value=float(value),
            reward=float(reward),
            next_state=self.normalize_state(next_state, update_stats=True),
            done=bool(done),
        )
        self.memory.append(experience)

    def compute_gae(self, rewards, values, next_values, dones):
        advantages = []
        gae = 0

        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = next_values[t]
            else:
                next_value = values[t + 1]

            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages.insert(0, gae)

        advantages = np.array(advantages, dtype=np.float32)
        returns = advantages + np.array(values, dtype=np.float32)

        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        return advantages, returns

    def update(self):
        if len(self.memory) < self.batch_size:
            return None

        print(f"PPO更新: 经验池大小={len(self.memory)}, 批次大小={self.batch_size}")

        states = np.stack([exp.state for exp in self.memory])
        actions = np.array([exp.action for exp in self.memory], dtype=np.int64)
        old_log_probs = np.array([exp.log_prob for exp in self.memory], dtype=np.float32)
        values = np.array([exp.value for exp in self.memory], dtype=np.float32)
        rewards = np.array([exp.reward for exp in self.memory], dtype=np.float32)
        dones = np.array([exp.done for exp in self.memory], dtype=np.float32)

        next_values = np.array(
            [self._evaluate_state_value(exp.next_state) for exp in self.memory],
            dtype=np.float32,
        )
        advantages, returns = self.compute_gae(rewards, values, next_values, dones)

        states_tensor = torch.FloatTensor(states).to(self.device)
        actions_tensor = torch.LongTensor(actions).to(self.device)
        old_log_probs_tensor = torch.FloatTensor(old_log_probs).to(self.device)
        returns_tensor = torch.FloatTensor(returns).to(self.device)
        advantages_tensor = torch.FloatTensor(advantages).to(self.device)

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy_loss = 0.0
        update_steps = 0

        for _ in range(self.ppo_epochs):
            indices = np.random.permutation(len(states))
            for start in range(0, len(states), self.batch_size):
                batch_indices = indices[start:start + self.batch_size]
                if len(batch_indices) == 0:
                    continue

                batch_states = states_tensor[batch_indices]
                batch_actions = actions_tensor[batch_indices]
                batch_old_log_probs = old_log_probs_tensor[batch_indices]
                batch_returns = returns_tensor[batch_indices]
                batch_advantages = advantages_tensor[batch_indices]

                logits, batch_values = self.policy_net(batch_states)
                probs = F.softmax(logits, dim=-1)
                action_dist = torch.distributions.Categorical(probs)
                new_log_probs = action_dist.log_prob(batch_actions)

                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(batch_values.squeeze(-1), batch_returns)
                entropy_loss = -action_dist.entropy().mean()
                total_loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss

                self.optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.max_grad_norm)
                self.optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy_loss += entropy_loss.item()
                update_steps += 1

        self.old_policy_net.load_state_dict(self.policy_net.state_dict())
        self.memory.clear()
        self.total_steps += len(states)
        self.epoch += 1

        denom = max(update_steps, 1)
        loss_info = {
            'policy_loss': total_policy_loss / denom,
            'value_loss': total_value_loss / denom,
            'entropy_loss': total_entropy_loss / denom,
            'total_steps': self.total_steps,
            'epoch': self.epoch,
            'avg_reward': float(np.mean(rewards)) if len(rewards) > 0 else 0.0,
        }
        print(
            f"PPO更新完成: 策略损失={loss_info['policy_loss']:.4f}, "
            f"价值损失={loss_info['value_loss']:.4f}, "
            f"熵损失={loss_info['entropy_loss']:.4f}"
        )
        return loss_info

    def get_action_definition(self, action_idx):
        return self.action_definitions.get(int(action_idx))

    def get_stats(self):
        return {
            'total_steps': self.total_steps,
            'memory_size': len(self.memory),
            'epoch': self.epoch,
            'batch_size': self.batch_size,
            'action_dim': self.action_dim,
            'state_dim': self.state_dim,
            'clip_epsilon': self.clip_epsilon,
            'entropy_coef': self.entropy_coef,
            'value_coef': self.value_coef,
            'ppo_epochs': self.ppo_epochs,
            'gae_lambda': self.gae_lambda,
        }

    def save(self, path):
        torch.save({
            'policy_net_state_dict': self.policy_net.state_dict(),
            'old_policy_net_state_dict': self.old_policy_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'total_steps': self.total_steps,
            'epoch': self.epoch,
            'config': self.config,
            'action_dim': self.action_dim,
            'state_dim': self.state_dim,
            'action_definitions': self.action_definitions,
        }, path)
        print(f"PPO模型已保存到: {path}")

    def load(self, path):
        try:
            checkpoint = torch.load(path, map_location=self.device)
            self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
            self.old_policy_net.load_state_dict(checkpoint['old_policy_net_state_dict'])
            if 'optimizer_state_dict' in checkpoint:
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.total_steps = checkpoint.get('total_steps', 0)
            self.epoch = checkpoint.get('epoch', 0)
            if 'action_definitions' in checkpoint:
                self.action_definitions = checkpoint['action_definitions']
            print(f"PPO模型已从 {path} 加载")
        except Exception as e:
            print(f"加载模型失败: {e}")
            print("使用初始化的模型")

    def reset(self):
        self.memory.clear()
        self.total_steps = 0
        self.epoch = 0
