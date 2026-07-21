# CEC.py
"""CEC: Critic Ensemble with optimistic tight exploration for discrete control."""
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from collections import deque, namedtuple

from .PPO import (
    RunningMeanStd,
    AttentionPolicyNetwork,
    HybridPolicyNetwork,
    PPOPolicyNetwork,
    PPOExperience,
)

CECExperience = PPOExperience


class EnsemblePolicyNetwork(nn.Module):
    """共享特征 + 策略头 + K 个 Q 头"""

    def __init__(self, backbone, feature_dim, action_dim, num_critics=3):
        super().__init__()
        self.backbone = backbone
        self.policy_head = nn.Linear(feature_dim, action_dim)
        self.critic_heads = nn.ModuleList([
            nn.Linear(feature_dim, action_dim) for _ in range(num_critics)
        ])
        self._init_heads()

    def _init_heads(self):
        for m in list(self.policy_head.modules()) + [
            layer for head in self.critic_heads for layer in head.modules()
        ]:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def encode(self, x):
        if isinstance(self.backbone, AttentionPolicyNetwork):
            global_x = x[:, :self.backbone.global_dim]
            pair_flat = x[:, self.backbone.global_dim:self.backbone.global_dim + self.backbone.num_pairs * self.backbone.pair_dim]
            pairs = pair_flat.view(-1, self.backbone.num_pairs, self.backbone.pair_dim)
            pair_emb = self.backbone.pair_proj(pairs)
            query = self.backbone.attn_query(global_x).unsqueeze(1)
            keys = self.backbone.attn_key(pair_emb)
            values = self.backbone.attn_value(pair_emb)
            scale = self.backbone.d_model ** 0.5
            attn_scores = torch.bmm(query, keys.transpose(1, 2)) / scale
            attn_weights = F.softmax(attn_scores, dim=-1)
            context = torch.bmm(attn_weights, values).squeeze(1)
            features = torch.cat([self.backbone.global_tower(global_x), context], dim=1)
            return self.backbone.merge(features)

        if isinstance(self.backbone, HybridPolicyNetwork):
            global_x = x[:, :self.backbone.global_dim]
            pair_x = x[:, self.backbone.global_dim:self.backbone.global_dim + self.backbone.pair_dim]
            features = torch.cat([
                self.backbone.global_tower(global_x),
                self.backbone.pair_tower(pair_x),
            ], dim=1)
            return self.backbone.merge(features)

        return self.backbone.feature_layers(x)

    def forward(self, x):
        features = self.encode(x)
        logits = self.policy_head(features)
        q_ensemble = torch.stack([head(features) for head in self.critic_heads], dim=0)
        return logits, q_ensemble


def _build_backbone(state_dim, action_dim, config):
    global_dim = config.get('global_dim', 16)
    pair_dim = config.get('pair_dim', 0)
    num_pairs = config.get('num_pairs', 8)
    hidden_dims = tuple(config.get('hidden_dims', [256, 128]))
    use_attention = config.get('use_attention', False)
    use_hybrid = (
        not use_attention and pair_dim > 0 and state_dim > global_dim
    )

    if use_attention:
        backbone = AttentionPolicyNetwork(
            global_dim=global_dim,
            pair_dim=pair_dim,
            num_pairs=num_pairs,
            d_model=config.get('attn_dim', 64),
            action_dim=action_dim,
            hidden_dims=hidden_dims,
        )
        feature_dim = hidden_dims[1]
    elif use_hybrid:
        backbone = HybridPolicyNetwork(
            global_dim=global_dim,
            pair_dim=pair_dim,
            action_dim=action_dim,
            hidden_dims=hidden_dims,
        )
        feature_dim = hidden_dims[1]
    else:
        backbone = PPOPolicyNetwork(state_dim, action_dim, hidden_dims)
        feature_dim = hidden_dims[1]
    return backbone, feature_dim


class CECAgent:
    """乐观 Critic 集成 + 紧致探索的离散策略智能体"""

    def __init__(self, state_dim=8, action_dim=3, config=None):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config or {}
        self._init_config()

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        backbone, feature_dim = _build_backbone(state_dim, action_dim, self.config)
        self.policy_net = EnsemblePolicyNetwork(
            backbone, feature_dim, action_dim, self.num_critics
        ).to(self.device)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        self.memory = deque(maxlen=self.memory_capacity)
        self.state_rms = RunningMeanStd(state_dim)
        self.total_steps = 0
        self.epoch = 0
        self.action_definitions = self._create_action_definitions(action_dim)
        print(
            f"创建 CEC: 状态={state_dim}维, 特征={feature_dim}维, "
            f"critic集成={self.num_critics}, 动作={action_dim}档"
        )

    def _init_config(self):
        self.gamma = self.config.get('gamma', 0.95)
        self.lr = self.config.get('lr', 3e-4)
        self.batch_size = self.config.get('batch_size', 16)
        self.memory_capacity = self.config.get('memory_capacity', 5000)
        self.ppo_epochs = self.config.get('ppo_epochs', 4)
        self.clip_epsilon = self.config.get('clip_epsilon', 0.2)
        self.value_coef = self.config.get('value_coef', 0.5)
        self.entropy_coef = self.config.get('entropy_coef', 0.01)
        self.gae_lambda = self.config.get('gae_lambda', 0.95)
        self.max_grad_norm = self.config.get('max_grad_norm', 0.5)
        self.num_critics = self.config.get('num_critics', 3)
        self.beta_0 = self.config.get('beta_0', 0.5)
        self.tau = self.config.get('tau', 0.1)
        self.q_bonus_coef = self.config.get('q_bonus_coef', 0.3)

    def _create_action_definitions(self, action_dim):
        definitions = {
            0: {'name': '简单负样本', 'strategy': 'easy'},
            1: {'name': '中等负样本', 'strategy': 'medium'},
            2: {'name': '困难负样本', 'strategy': 'hard'},
        }
        if action_dim != 3:
            definitions = {i: {'name': f'策略{i}', 'strategy': 'medium'} for i in range(action_dim)}
        return definitions

    def normalize_state(self, state, update_stats=False):
        if isinstance(state, np.ndarray):
            state_np = state
        elif isinstance(state, torch.Tensor):
            state_np = state.detach().cpu().numpy()
        else:
            state_np = np.asarray(state, dtype=np.float32)
        state_np = state_np.flatten().astype(np.float32)
        if update_stats:
            self.state_rms.update(state_np)
        if self.state_rms.count > 20:
            return self.state_rms.normalize(state_np)
        return state_np

    def _optimistic_q(self, q_ensemble):
        """q_ensemble: [K, B, A] → 乐观 Q + 紧致探索系数"""
        q_mean = q_ensemble.mean(dim=0)
        q_std = q_ensemble.std(dim=0)
        uncertainty = q_std.mean(dim=-1, keepdim=True)
        beta = self.beta_0 * uncertainty / (uncertainty + self.tau)
        return q_mean + beta * q_std

    def _evaluate_state_value(self, state):
        state_tensor = torch.FloatTensor(self.normalize_state(state)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            _, q_ensemble = self.policy_net(state_tensor)
            optimistic_q = self._optimistic_q(q_ensemble)
            value = optimistic_q.max(dim=-1).values
        return float(value.item())

    def select_action(self, state, training=True, action_prior=None, prior_weight=0.0):
        state_tensor = torch.FloatTensor(self.normalize_state(state)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits, q_ensemble = self.policy_net(state_tensor)
            optimistic_q = self._optimistic_q(q_ensemble)
            scores = logits + self.q_bonus_coef * optimistic_q
            probs = F.softmax(scores, dim=-1)

            if action_prior is not None:
                prior = torch.FloatTensor(action_prior).to(self.device)
                prior = prior / prior.sum()
                probs = (1.0 - prior_weight) * probs + prior_weight * prior
                probs = probs / probs.sum()

            action_dist = torch.distributions.Categorical(probs)
            action = action_dist.sample() if training else torch.argmax(probs, dim=-1)
            log_prob = action_dist.log_prob(action)
            value = optimistic_q.gather(1, action.unsqueeze(-1)).squeeze(-1)

        action_np = int(action.item())
        action_def = self.action_definitions.get(action_np, {'name': f'策略{action_np}', 'strategy': 'medium'})
        probs_np = probs.squeeze(0).cpu().numpy()
        action_info = {
            'action': action_np,
            'action_name': action_def['name'],
            'strategy': action_def['strategy'],
            'log_prob': float(log_prob.item()),
            'value': float(value.item()),
            'probs': probs_np.tolist(),
            'action_type': 'discrete',
        }
        return action_np, action_info['log_prob'], action_info['value'], probs_np, action_info

    def store_experience(self, state, action, log_prob, value, reward, next_state, done):
        self.memory.append(CECExperience(
            state=self.normalize_state(state, update_stats=True),
            action=int(action),
            log_prob=float(log_prob),
            value=float(value),
            reward=float(reward),
            next_state=self.normalize_state(next_state, update_stats=True),
            done=bool(done),
        ))

    def compute_gae(self, rewards, values, next_values, dones):
        advantages = []
        gae = 0.0
        for t in reversed(range(len(rewards))):
            next_value = next_values[t] if t == len(rewards) - 1 else values[t + 1]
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

        print(f"CEC更新: 经验池大小={len(self.memory)}, 批次大小={self.batch_size}")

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
        total_critic_loss = 0.0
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

                logits, q_ensemble = self.policy_net(batch_states)
                optimistic_q = self._optimistic_q(q_ensemble)
                scores = logits + self.q_bonus_coef * optimistic_q.detach()
                probs = F.softmax(scores, dim=-1)
                action_dist = torch.distributions.Categorical(probs)
                new_log_probs = action_dist.log_prob(batch_actions)

                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                critic_loss = 0.0
                for k in range(q_ensemble.shape[0]):
                    q_selected = q_ensemble[k].gather(1, batch_actions.unsqueeze(1)).squeeze(1)
                    critic_loss = critic_loss + F.mse_loss(q_selected, batch_returns)
                critic_loss = critic_loss / q_ensemble.shape[0]

                entropy_loss = -action_dist.entropy().mean()
                total_loss = (
                    policy_loss
                    + self.value_coef * critic_loss
                    + self.entropy_coef * entropy_loss
                )

                self.optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.max_grad_norm)
                self.optimizer.step()

                total_policy_loss += policy_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy_loss += entropy_loss.item()
                update_steps += 1

        self.memory.clear()
        self.total_steps += len(states)
        self.epoch += 1
        denom = max(update_steps, 1)
        loss_info = {
            'policy_loss': total_policy_loss / denom,
            'critic_loss': total_critic_loss / denom,
            'entropy_loss': total_entropy_loss / denom,
            'total_steps': self.total_steps,
            'epoch': self.epoch,
            'avg_reward': float(np.mean(rewards)) if len(rewards) > 0 else 0.0,
            'algorithm': 'cec',
        }
        print(
            f"CEC更新完成: 策略损失={loss_info['policy_loss']:.4f}, "
            f"critic损失={loss_info['critic_loss']:.4f}"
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
            'num_critics': self.num_critics,
            'algorithm': 'cec',
        }

    def save(self, path):
        torch.save({
            'policy_net_state_dict': self.policy_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'total_steps': self.total_steps,
            'epoch': self.epoch,
            'config': self.config,
            'action_dim': self.action_dim,
            'state_dim': self.state_dim,
            'action_definitions': self.action_definitions,
        }, path)
        print(f"CEC 模型已保存到: {path}")

    def load(self, path):
        try:
            checkpoint = torch.load(path, map_location=self.device)
            self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
            if 'optimizer_state_dict' in checkpoint:
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.total_steps = checkpoint.get('total_steps', 0)
            self.epoch = checkpoint.get('epoch', 0)
            if 'action_definitions' in checkpoint:
                self.action_definitions = checkpoint['action_definitions']
            print(f"CEC 模型已从 {path} 加载")
        except Exception as e:
            print(f"加载 CEC 模型失败: {e}")
