# ContinuousThresholdBandit.py
"""Neural Linear Thompson Sampling — 连续相似度阈值动作 [thresh_min, thresh_max]"""
import torch
import torch.optim as optim
import numpy as np
from collections import deque

from .PPO import RunningMeanStd
from .ContextualBandit import AttentionFeatureEncoder, HybridFeatureEncoder, MLPFeatureEncoder


class ContinuousThresholdBanditAgent:
    """共享编码器 + 单臂线性后验，输出动态余弦相似度阈值"""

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

        self.thresh_min = float(self.config.get('thresh_min', 0.6))
        self.thresh_max = float(self.config.get('thresh_max', 0.9))
        self.explore_noise = float(self.config.get('explore_noise', 0.015))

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
        self.replay_batch = self.config.get('replay_batch', 8)
        self.max_grad_norm = self.config.get('max_grad_norm', 0.5)

        self.optimizer = optim.Adam(self.encoder.parameters(), lr=self.encoder_lr)
        self.A_inv = np.eye(self.feature_dim, dtype=np.float64) / self.lambda_prior
        self.b = np.zeros(self.feature_dim, dtype=np.float64)
        self.action_counts = 0
        self.replay = deque(maxlen=self.config.get('memory_capacity', 5000))
        self.state_rms = RunningMeanStd(state_dim)
        self.total_steps = 0
        self.last_threshold = (self.thresh_min + self.thresh_max) / 2.0
        self.warm_start_threshold = self.config.get('warm_start_threshold', None)
        self.warm_start_span = float(self.config.get('warm_start_span', 0.35))
        self.training_progress = 0.0
        print(
            f"创建连续阈值 Bandit: 状态={state_dim}维, 特征={self.feature_dim}维, "
            f"阈值=[{self.thresh_min:.2f}, {self.thresh_max:.2f}]"
        )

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

    def _score_to_threshold(self, score):
        prob = 1.0 / (1.0 + np.exp(-float(score)))
        return self.thresh_min + (self.thresh_max - self.thresh_min) * prob

    def _encode_numpy(self, state_tensor):
        with torch.no_grad():
            phi = self.encoder(state_tensor).squeeze(0).cpu().numpy().astype(np.float64)
        return phi

    def _thompson_threshold(self, phi, training=True):
        theta = self.A_inv @ self.b
        cov = self.v_explore * self.A_inv
        try:
            theta_sample = np.random.multivariate_normal(theta, cov)
        except np.linalg.LinAlgError:
            theta_sample = theta + np.random.randn(self.feature_dim) * self.v_explore
        score = float(phi @ theta_sample)
        threshold = self._score_to_threshold(score)
        if training:
            threshold += np.random.normal(0.0, self.explore_noise)
        threshold = float(np.clip(threshold, self.thresh_min, self.thresh_max))
        return threshold, score

    def get_last_threshold(self):
        return self.last_threshold

    def get_posterior_probs(self, state):
        """兼容接口：将阈值映射为伪离散分布供状态特征使用"""
        state_tensor = torch.FloatTensor(
            self.normalize_state(state, update_stats=False)
        ).unsqueeze(0).to(self.device)
        phi = self._encode_numpy(state_tensor)
        score = float(phi @ (self.A_inv @ self.b))
        t = self._score_to_threshold(score)
        mid = (self.thresh_min + self.thresh_max) / 2.0
        easy = float(np.clip((mid - t) / max(mid - self.thresh_min, 1e-6), 0.05, 0.9))
        hard = float(np.clip((t - mid) / max(self.thresh_max - mid, 1e-6), 0.05, 0.9))
        medium = float(np.clip(1.0 - easy - hard, 0.05, 0.9))
        probs = np.array([easy, medium, hard], dtype=np.float64)
        return (probs / probs.sum()).astype(np.float64)

    def get_last_posterior_probs(self):
        t = self.last_threshold
        mid = (self.thresh_min + self.thresh_max) / 2.0
        easy = max(0.05, (mid - t) / max(mid - self.thresh_min, 1e-6))
        hard = max(0.05, (t - mid) / max(self.thresh_max - mid, 1e-6))
        medium = max(0.05, 1.0 - easy - hard)
        probs = np.array([easy, medium, hard], dtype=np.float64)
        return (probs / probs.sum()).astype(np.float64)

    def set_training_progress(self, progress):
        self.training_progress = float(progress)

    def select_action(self, state, training=True, action_prior=None, prior_weight=0.0):
        state_np = self.normalize_state(state, update_stats=True)
        state_tensor = torch.FloatTensor(state_np).unsqueeze(0).to(self.device)
        phi = self._encode_numpy(state_tensor)
        threshold, score = self._thompson_threshold(phi, training=training)

        if action_prior is not None and prior_weight > 0:
            prior = np.asarray(action_prior, dtype=np.float64).flatten()
            if prior.size >= 3:
                prior_hard = float(prior[2])
                prior_t = self.thresh_min + prior_hard * (self.thresh_max - self.thresh_min)
                threshold = float(
                    np.clip(
                        (1.0 - prior_weight) * threshold + prior_weight * prior_t,
                        self.thresh_min,
                        self.thresh_max,
                    )
                )

        if self.warm_start_threshold is not None and training:
            warm = float(self.warm_start_threshold)
            span = max(self.warm_start_span, 1e-6)
            blend = max(0.0, 1.0 - self.training_progress / span)
            threshold = float(
                np.clip(blend * warm + (1.0 - blend) * threshold, self.thresh_min, self.thresh_max)
            )

        self.last_threshold = threshold
        action_info = {
            'action': 0,
            'action_name': f'阈值={threshold:.3f}',
            'strategy': 'threshold',
            'threshold': threshold,
            'log_prob': 0.0,
            'value': score,
            'probs': None,
            'action_type': 'continuous',
        }
        return 0, 0.0, score, None, action_info

    def _update_linear_posterior(self, phi, reward):
        phi = phi.reshape(-1, 1)
        Ainv_phi = self.A_inv @ phi
        denom = 1.0 + float((phi.T @ Ainv_phi).item())
        self.A_inv -= (Ainv_phi @ Ainv_phi.T) / denom
        self.b += float(reward) * phi.flatten()
        self.action_counts += 1

    def _train_encoder_step(self, state_tensor, reward):
        self.optimizer.zero_grad()
        phi = self.encoder(state_tensor).squeeze(0)
        theta = torch.FloatTensor(self.A_inv @ self.b).to(self.device)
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
            state_np, reward = self.replay[idx]
            state_tensor = torch.FloatTensor(state_np).unsqueeze(0).to(self.device)
            phi = self.encoder(state_tensor).squeeze(0)
            theta = torch.FloatTensor(self.A_inv @ self.b).to(self.device)
            pred = torch.dot(phi, theta)
            total_loss = total_loss + (pred - float(reward)) ** 2
        total_loss = total_loss / self.replay_batch
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), self.max_grad_norm)
        self.optimizer.step()

    def update(self, state, action_info, reward, next_state=None, done=False):
        state_np = self.normalize_state(state, update_stats=True)
        state_tensor = torch.FloatTensor(state_np).unsqueeze(0).to(self.device)
        phi = self._encode_numpy(state_tensor)

        self._update_linear_posterior(phi, float(reward))
        self.replay.append((state_np, float(reward)))
        enc_loss = self._train_encoder_step(state_tensor, reward)
        self._replay_update()

        self.total_steps += 1
        return {
            'reward': float(reward),
            'encoder_loss': enc_loss,
            'threshold': action_info.get('threshold', self.last_threshold),
            'total_steps': self.total_steps,
        }

    def get_stats(self):
        return {
            'total_steps': self.total_steps,
            'memory_size': len(self.replay),
            'last_threshold': self.last_threshold,
            'feature_dim': self.feature_dim,
            'algorithm': 'continuous_threshold_bandit',
        }

    def get_action_definition(self, action_idx=0):
        return {
            'name': f'阈值={self.last_threshold:.3f}',
            'strategy': 'threshold',
        }
