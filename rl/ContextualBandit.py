# ContextualBandit.py
"""Neural Linear Thompson Sampling — 适合短步数、逐步独立决策的负样本策略选择"""
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from collections import deque

from .PPO import RunningMeanStd


class AttentionFeatureEncoder(nn.Module):
    """attention 状态 → 低维特征 φ(s)"""

    def __init__(self, global_dim=16, pair_dim=1537, num_pairs=8, d_model=64,
                 hidden_dims=(256, 128)):
        super().__init__()
        self.global_dim = global_dim
        self.pair_dim = pair_dim
        self.num_pairs = num_pairs
        self.d_model = d_model
        self.out_dim = hidden_dims[1]

        self.global_tower = nn.Sequential(
            nn.Linear(global_dim, hidden_dims[0] // 2),
            nn.ReLU(),
        )
        self.pair_proj = nn.Sequential(
            nn.Linear(pair_dim, d_model),
            nn.ReLU(),
        )
        self.attn_query = nn.Linear(global_dim, d_model)
        self.attn_key = nn.Linear(d_model, d_model, bias=False)
        self.attn_value = nn.Linear(d_model, d_model, bias=False)
        merge_dim = hidden_dims[0] // 2 + d_model
        self.merge = nn.Sequential(
            nn.Linear(merge_dim, hidden_dims[1]),
            nn.ReLU(),
        )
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
        return self.merge(features)


class HybridFeatureEncoder(nn.Module):
    """hybrid 状态 → 低维特征"""

    def __init__(self, global_dim=16, pair_dim=1537, hidden_dims=(256, 128)):
        super().__init__()
        self.global_dim = global_dim
        self.pair_dim = pair_dim
        self.out_dim = hidden_dims[1]
        self.global_tower = nn.Sequential(
            nn.Linear(global_dim, hidden_dims[0] // 2),
            nn.ReLU(),
        )
        self.pair_tower = nn.Sequential(
            nn.Linear(pair_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], hidden_dims[0] // 2),
            nn.ReLU(),
        )
        self.merge = nn.Sequential(
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
        )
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
        return self.merge(features)


class MLPFeatureEncoder(nn.Module):
    def __init__(self, state_dim, hidden_dims=(64, 32)):
        super().__init__()
        self.out_dim = hidden_dims[1]
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class ContextualBanditAgent:
    """Neural Linear Thompson Sampling：共享编码器 + 每臂线性后验"""

    def __init__(self, state_dim=8, action_dim=3, config=None):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config or {}
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.global_dim = self.config.get('global_dim', 16)
        self.pair_dim = self.config.get('pair_dim', 0)
        self.num_pairs = self.config.get('num_pairs', 8)
        self.use_attention = self.config.get('use_attention', False)
        self.use_hybrid = (
            not self.use_attention
            and self.pair_dim > 0
            and state_dim > self.global_dim
        )
        hidden_dims = tuple(self.config.get('hidden_dims', [256, 128]))

        if self.use_attention:
            self.encoder = AttentionFeatureEncoder(
                global_dim=self.global_dim,
                pair_dim=self.pair_dim,
                num_pairs=self.num_pairs,
                d_model=self.config.get('attn_dim', 64),
                hidden_dims=hidden_dims,
            ).to(self.device)
        elif self.use_hybrid:
            self.encoder = HybridFeatureEncoder(
                global_dim=self.global_dim,
                pair_dim=self.pair_dim,
                hidden_dims=hidden_dims,
            ).to(self.device)
        else:
            self.encoder = MLPFeatureEncoder(state_dim, hidden_dims).to(self.device)

        self.feature_dim = self.encoder.out_dim
        self.encoder_lr = self.config.get('encoder_lr', 1e-3)
        self.lambda_prior = self.config.get('lambda_prior', 1.0)
        self.v_explore = self.config.get('v_explore', 0.25)
        self.selection = self.config.get('selection', 'thompson')
        self.ucb_alpha = float(self.config.get('ucb_alpha', 0.6))
        self.ucb_alpha_early = float(self.config.get('ucb_alpha_early', 0.9))
        self.ucb_alpha_late = float(self.config.get('ucb_alpha_late', 0.35))
        self.training_progress = 0.0
        self.replay_batch = self.config.get('replay_batch', 8)
        self.max_grad_norm = self.config.get('max_grad_norm', 0.5)

        self.optimizer = optim.Adam(self.encoder.parameters(), lr=self.encoder_lr)
        self.A_inv = [
            np.eye(self.feature_dim, dtype=np.float64) / self.lambda_prior
            for _ in range(action_dim)
        ]
        self.b = [np.zeros(self.feature_dim, dtype=np.float64) for _ in range(action_dim)]
        self.action_counts = np.zeros(action_dim, dtype=np.int64)
        self.replay = deque(maxlen=self.config.get('memory_capacity', 5000))
        self.state_rms = RunningMeanStd(state_dim)
        self.total_steps = 0
        self.last_posterior_probs = np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float64)
        self.posterior_link_weight = self.config.get('posterior_link_weight', 0.55)
        self.action_definitions = self._create_action_definitions(action_dim)
        algo_name = 'Neural-LinUCB' if self.selection == 'ucb' else 'Neural-LinTS'
        print(
            f"创建 {algo_name} Bandit: 状态={state_dim}维, "
            f"特征={self.feature_dim}维, 动作={action_dim}档"
        )

    def set_training_progress(self, progress):
        self.training_progress = float(progress)

    def _current_ucb_alpha(self):
        if self.training_progress < 0.35:
            return self.ucb_alpha_early
        if self.training_progress > 0.75:
            return self.ucb_alpha_late
        return self.ucb_alpha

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
        if self.state_rms.count > 5:
            return self.state_rms.normalize(state_np)
        return state_np

    def _state_tensor(self, state, update_stats=False):
        state_np = self.normalize_state(state, update_stats=update_stats)
        return torch.FloatTensor(state_np).unsqueeze(0).to(self.device)

    def _encode_numpy(self, state_tensor):
        with torch.no_grad():
            phi = self.encoder(state_tensor).squeeze(0).cpu().numpy().astype(np.float64)
        return phi

    def _posterior_mean_scores(self, phi):
        return np.array([
            float(phi @ (self.A_inv[a] @ self.b[a])) for a in range(self.action_dim)
        ], dtype=np.float64)

    def get_posterior_probs(self, state):
        """Thompson 后验均值 → 策略偏好分布"""
        state_tensor = self._state_tensor(state, update_stats=False)
        phi = self._encode_numpy(state_tensor)
        scores = self._posterior_mean_scores(phi)
        scores = scores - scores.max()
        probs = np.exp(scores)
        probs = probs / max(probs.sum(), 1e-8)
        return probs.astype(np.float64)

    def get_last_posterior_probs(self):
        return self.last_posterior_probs.copy()

    def _linked_action_prior(self, state_np, action_prior=None):
        """将状态 prior_hard 与 Thompson 后验联动"""
        posterior = self.get_posterior_probs(state_np)
        self.last_posterior_probs = posterior
        if len(state_np) < 24:
            return action_prior, posterior

        prior_hard = float(state_np[23])
        prior_easy = float(np.clip(1.0 - prior_hard - 0.28, 0.08, 0.65))
        prior_medium = float(np.clip(1.0 - prior_easy - prior_hard, 0.10, 0.55))
        heuristic = np.array([prior_easy, prior_medium, prior_hard], dtype=np.float64)
        heuristic = heuristic / heuristic.sum()

        w = self.posterior_link_weight
        linked = w * posterior + (1.0 - w) * heuristic
        if action_prior is not None:
            ext = self._safe_probs(action_prior)
            linked = 0.6 * linked + 0.4 * ext
        linked = self._safe_probs(linked)
        return linked, posterior

    def _ucb_scores(self, phi):
        alpha = self._current_ucb_alpha()
        scores = []
        for a in range(self.action_dim):
            theta = self.A_inv[a] @ self.b[a]
            mean = float(phi @ theta)
            conf = alpha * float(np.sqrt(max(phi @ self.A_inv[a] @ phi, 1e-12)))
            scores.append(mean + conf)
        return np.array(scores, dtype=np.float64)

    def _thompson_scores(self, phi):
        scores = []
        for a in range(self.action_dim):
            theta = self.A_inv[a] @ self.b[a]
            cov = self.v_explore * self.A_inv[a]
            try:
                theta_sample = np.random.multivariate_normal(theta, cov)
            except np.linalg.LinAlgError:
                theta_sample = theta + np.random.randn(self.feature_dim) * self.v_explore
            scores.append(float(phi @ theta_sample))
        return np.array(scores, dtype=np.float64)

    def _safe_probs(self, probs):
        probs = np.asarray(probs, dtype=np.float64).flatten()
        probs = np.nan_to_num(probs, nan=1.0 / len(probs), posinf=1.0, neginf=0.0)
        probs = np.clip(probs, 1e-8, None)
        return (probs / probs.sum()).astype(np.float32)

    def _scores_to_probs(self, scores, action_prior=None, prior_weight=0.0, temperature=1.0):
        scores = np.asarray(scores, dtype=np.float64)
        scores = np.nan_to_num(scores, nan=0.0)
        logits = scores / max(temperature, 1e-6)
        logits = logits - logits.max()
        probs = np.exp(logits)
        probs = self._safe_probs(probs)
        if action_prior is not None:
            prior = self._safe_probs(action_prior)
            probs = self._safe_probs((1.0 - prior_weight) * probs + prior_weight * prior)
        return probs

    def select_action(self, state, training=True, action_prior=None, prior_weight=0.0):
        state_np = self.normalize_state(state, update_stats=True)
        linked_prior, posterior = self._linked_action_prior(state_np, action_prior)
        prior_weight = max(prior_weight, 0.15)

        state_tensor = torch.FloatTensor(state_np).unsqueeze(0).to(self.device)
        phi = self._encode_numpy(state_tensor)
        if self.selection == 'ucb':
            scores = self._ucb_scores(phi)
            probs = self._scores_to_probs(scores, linked_prior, prior_weight, temperature=0.35)
            self.last_posterior_probs = posterior
            if training:
                action = int(np.argmax(scores))
            else:
                action = int(np.argmax([
                    float(phi @ (self.A_inv[a] @ self.b[a])) for a in range(self.action_dim)
                ]))
        else:
            scores = self._thompson_scores(phi)
            probs = self._scores_to_probs(scores, linked_prior, prior_weight)
            self.last_posterior_probs = posterior
            if training:
                action = int(np.random.choice(self.action_dim, p=probs))
            else:
                action = int(np.argmax(probs))

        log_prob = float(np.log(probs[action] + 1e-8))
        value = float(scores[action])
        action_def = self.action_definitions.get(action, {'name': f'策略{action}', 'strategy': 'medium'})
        action_info = {
            'action': action,
            'action_name': action_def['name'],
            'strategy': action_def['strategy'],
            'log_prob': log_prob,
            'value': value,
            'probs': probs.tolist(),
            'action_type': 'discrete',
        }
        return action, log_prob, value, probs, action_info

    def _update_linear_posterior(self, action, phi, reward):
        phi = phi.reshape(-1, 1)
        Ainv_phi = self.A_inv[action] @ phi
        denom = 1.0 + float((phi.T @ Ainv_phi).item())
        self.A_inv[action] -= (Ainv_phi @ Ainv_phi.T) / denom
        self.b[action] += reward * phi.flatten()
        self.action_counts[action] += 1

    def _train_encoder_step(self, state_tensor, action, reward):
        self.optimizer.zero_grad()
        phi = self.encoder(state_tensor).squeeze(0)
        theta = torch.FloatTensor(self.A_inv[action] @ self.b[action]).to(self.device)
        pred = torch.dot(phi, theta)
        loss = (pred - float(reward)) ** 2
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), self.max_grad_norm)
        self.optimizer.step()
        return float(loss.item())

    def _replay_update(self):
        if len(self.replay) < self.replay_batch:
            return
        indices = np.random.choice(len(self.replay), size=self.replay_batch, replace=False)
        self.optimizer.zero_grad()
        total_loss = 0.0
        for idx in indices:
            state_np, action, reward = self.replay[idx]
            state_tensor = torch.FloatTensor(state_np).unsqueeze(0).to(self.device)
            phi = self.encoder(state_tensor).squeeze(0)
            theta = torch.FloatTensor(self.A_inv[action] @ self.b[action]).to(self.device)
            pred = torch.dot(phi, theta)
            total_loss = total_loss + (pred - float(reward)) ** 2
        total_loss = total_loss / self.replay_batch
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), self.max_grad_norm)
        self.optimizer.step()

    def update(self, state, action_info, reward, next_state=None, done=False):
        action = int(action_info['action'])
        state_np = self.normalize_state(state, update_stats=True)
        state_tensor = torch.FloatTensor(state_np).unsqueeze(0).to(self.device)
        phi = self._encode_numpy(state_tensor)

        self._update_linear_posterior(action, phi, float(reward))
        self.replay.append((state_np, action, float(reward)))
        enc_loss = self._train_encoder_step(state_tensor, action, reward)
        self._replay_update()

        self.total_steps += 1
        return {
            'reward': float(reward),
            'encoder_loss': enc_loss,
            'action_counts': self.action_counts.tolist(),
            'total_steps': self.total_steps,
        }

    def get_action_definition(self, action_idx):
        return self.action_definitions.get(int(action_idx))

    def get_stats(self):
        return {
            'total_steps': self.total_steps,
            'memory_size': len(self.replay),
            'action_counts': self.action_counts.tolist(),
            'feature_dim': self.feature_dim,
            'algorithm': 'neural_lints',
        }

    def save(self, path):
        torch.save({
            'encoder_state_dict': self.encoder.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'A_inv': self.A_inv,
            'b': self.b,
            'action_counts': self.action_counts,
            'last_posterior_probs': self.last_posterior_probs,
            'total_steps': self.total_steps,
            'config': self.config,
            'state_dim': self.state_dim,
            'action_dim': self.action_dim,
            'action_definitions': self.action_definitions,
        }, path)
        print(f"Bandit 模型已保存到: {path}")

    def load(self, path):
        try:
            checkpoint = torch.load(path, map_location=self.device)
            self.encoder.load_state_dict(checkpoint['encoder_state_dict'])
            if 'optimizer_state_dict' in checkpoint:
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.A_inv = checkpoint['A_inv']
            self.b = checkpoint['b']
            self.action_counts = checkpoint['action_counts']
            self.last_posterior_probs = checkpoint.get(
                'last_posterior_probs', self.last_posterior_probs
            )
            self.total_steps = checkpoint.get('total_steps', 0)
            if 'action_definitions' in checkpoint:
                self.action_definitions = checkpoint['action_definitions']
            print(f"Bandit 模型已从 {path} 加载")
        except Exception as e:
            print(f"加载 Bandit 模型失败: {e}")
