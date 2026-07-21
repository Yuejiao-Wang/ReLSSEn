# ThresholdLinUCBBandit.py
"""离散化阈值臂 + Neural LinUCB：适合短步数、每 batch 独立决策的连续阈值任务"""
import torch
import torch.optim as optim
import numpy as np
from collections import deque

from .PPO import RunningMeanStd
from .ContextualBandit import AttentionFeatureEncoder, HybridFeatureEncoder, MLPFeatureEncoder


class ThresholdLinUCBBanditAgent:
    """将 [thresh_min, thresh_max] 离散为 K 臂，Neural LinUCB 选臂"""

    def __init__(self, state_dim=8, config=None):
        self.state_dim = state_dim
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
        self.ucb_alpha = float(self.config.get('ucb_alpha', 0.6))
        self.ucb_alpha_early = float(self.config.get('ucb_alpha_early', 0.9))
        self.ucb_alpha_late = float(self.config.get('ucb_alpha_late', 0.35))
        self.replay_batch = self.config.get('replay_batch', 8)
        self.max_grad_norm = self.config.get('max_grad_norm', 0.5)

        self.thresh_min = float(self.config.get('thresh_min', 0.6))
        self.thresh_max = float(self.config.get('thresh_max', 0.9))
        self.num_arms = int(self.config.get('num_threshold_arms', 7))
        self.threshold_values = np.linspace(
            self.thresh_min, self.thresh_max, self.num_arms, dtype=np.float64,
        )
        self.warm_start_threshold = self.config.get('warm_start_threshold', 0.75)
        self.warm_start_span = float(self.config.get('warm_start_span', 0.35))
        self.training_progress = 0.0

        self.optimizer = optim.Adam(self.encoder.parameters(), lr=self.encoder_lr)
        self.A_inv = [
            np.eye(self.feature_dim, dtype=np.float64) / self.lambda_prior
            for _ in range(self.num_arms)
        ]
        self.b = [np.zeros(self.feature_dim, dtype=np.float64) for _ in range(self.num_arms)]
        self.arm_counts = np.zeros(self.num_arms, dtype=np.int64)
        self.replay = deque(maxlen=self.config.get('memory_capacity', 5000))
        self.state_rms = RunningMeanStd(state_dim)
        self.total_steps = 0
        self.last_threshold = float(self.warm_start_threshold or (self.thresh_min + self.thresh_max) / 2)
        self.last_arm = int(np.argmin(np.abs(self.threshold_values - self.last_threshold)))

        print(
            f"创建 Threshold LinUCB: 状态={state_dim}维, 特征={self.feature_dim}维, "
            f"阈值臂={self.num_arms}档 [{self.thresh_min:.2f}, {self.thresh_max:.2f}]"
        )

    def set_training_progress(self, progress):
        self.training_progress = float(progress)

    def _current_alpha(self):
        if self.training_progress < 0.35:
            return self.ucb_alpha_early
        if self.training_progress > 0.75:
            return self.ucb_alpha_late
        return self.ucb_alpha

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

    def _encode_numpy(self, state_tensor):
        with torch.no_grad():
            phi = self.encoder(state_tensor).squeeze(0).cpu().numpy().astype(np.float64)
        return phi

    def _ucb_scores(self, phi):
        alpha = self._current_alpha()
        scores = []
        for a in range(self.num_arms):
            theta = self.A_inv[a] @ self.b[a]
            mean = float(phi @ theta)
            conf = alpha * float(np.sqrt(max(phi @ self.A_inv[a] @ phi, 1e-12)))
            scores.append(mean + conf)
        return np.array(scores, dtype=np.float64)

    def _prior_threshold(self, action_prior):
        if action_prior is None or len(action_prior) < 3:
            return None
        prior = np.asarray(action_prior, dtype=np.float64).flatten()
        prior_hard = float(prior[2])
        return self.thresh_min + prior_hard * (self.thresh_max - self.thresh_min)

    def get_posterior_probs(self, state):
        state_tensor = torch.FloatTensor(
            self.normalize_state(state, update_stats=False)
        ).unsqueeze(0).to(self.device)
        phi = self._encode_numpy(state_tensor)
        scores = np.array([
            float(phi @ (self.A_inv[a] @ self.b[a])) for a in range(self.num_arms)
        ], dtype=np.float64)
        scores = scores - scores.max()
        probs = np.exp(scores)
        probs = probs / max(probs.sum(), 1e-8)
        return probs.astype(np.float64)

    def get_last_posterior_probs(self):
        probs = np.zeros(3, dtype=np.float64)
        t = self.last_threshold
        mid = (self.thresh_min + self.thresh_max) / 2.0
        probs[0] = max(0.05, (mid - t) / max(mid - self.thresh_min, 1e-6))
        probs[2] = max(0.05, (t - mid) / max(self.thresh_max - mid, 1e-6))
        probs[1] = max(0.05, 1.0 - probs[0] - probs[2])
        return probs / probs.sum()

    def select_action(self, state, training=True, action_prior=None, prior_weight=0.0):
        state_np = self.normalize_state(state, update_stats=True)
        state_tensor = torch.FloatTensor(state_np).unsqueeze(0).to(self.device)
        phi = self._encode_numpy(state_tensor)
        scores = self._ucb_scores(phi)

        if training:
            action = int(np.argmax(scores))
        else:
            action = int(np.argmax([
                float(phi @ (self.A_inv[a] @ self.b[a])) for a in range(self.num_arms)
            ]))

        threshold = float(self.threshold_values[action])
        prior_t = self._prior_threshold(action_prior)
        if prior_t is not None and prior_weight > 0:
            threshold = float(
                np.clip(
                    (1.0 - prior_weight) * threshold + prior_weight * prior_t,
                    self.thresh_min,
                    self.thresh_max,
                )
            )
            action = int(np.argmin(np.abs(self.threshold_values - threshold)))

        if self.warm_start_threshold is not None and training:
            warm = float(self.warm_start_threshold)
            span = max(self.warm_start_span, 1e-6)
            blend = max(0.0, 1.0 - self.training_progress / span)
            threshold = float(
                np.clip(blend * warm + (1.0 - blend) * threshold, self.thresh_min, self.thresh_max)
            )
            action = int(np.argmin(np.abs(self.threshold_values - threshold)))

        self.last_threshold = threshold
        self.last_arm = action
        action_info = {
            'action': action,
            'arm_idx': action,
            'action_name': f'阈值={threshold:.3f}(臂{action})',
            'strategy': 'threshold',
            'threshold': threshold,
            'log_prob': 0.0,
            'value': float(scores[action]),
            'probs': None,
            'action_type': 'continuous',
            'ucb_scores': scores.tolist(),
        }
        return action, 0.0, float(scores[action]), None, action_info

    def _update_linear_posterior(self, action, phi, reward):
        phi = phi.reshape(-1, 1)
        Ainv_phi = self.A_inv[action] @ phi
        denom = 1.0 + float((phi.T @ Ainv_phi).item())
        self.A_inv[action] -= (Ainv_phi @ Ainv_phi.T) / denom
        self.b[action] += float(reward) * phi.flatten()
        self.arm_counts[action] += 1

    def _train_encoder_step(self, state_tensor, reward, action):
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
        action = int(action_info.get('arm_idx', action_info.get('action', self.last_arm)))
        state_np = self.normalize_state(state, update_stats=True)
        state_tensor = torch.FloatTensor(state_np).unsqueeze(0).to(self.device)
        phi = self._encode_numpy(state_tensor)

        self._update_linear_posterior(action, phi, float(reward))
        self.replay.append((state_np, action, float(reward)))
        enc_loss = self._train_encoder_step(state_tensor, reward, action)
        self._replay_update()

        self.total_steps += 1
        return {
            'reward': float(reward),
            'encoder_loss': enc_loss,
            'threshold': action_info.get('threshold', self.last_threshold),
            'arm': action,
            'total_steps': self.total_steps,
        }

    def get_action_definition(self, action_idx=0):
        idx = int(action_idx) % self.num_arms
        return {
            'name': f'阈值臂{idx}={self.threshold_values[idx]:.3f}',
            'strategy': 'threshold',
        }

    def get_stats(self):
        return {
            'total_steps': self.total_steps,
            'memory_size': len(self.replay),
            'last_threshold': self.last_threshold,
            'arm_counts': self.arm_counts.tolist(),
            'feature_dim': self.feature_dim,
            'algorithm': 'threshold_linucb',
        }
