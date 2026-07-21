# DPPO.py
"""Dynamic entropy + smooth clipping PPO for short-horizon discrete control."""
import numpy as np
import torch
import torch.nn.functional as F

from .PPO import PPOAgent


class DPPOAgent(PPOAgent):
    """DPPO: 动态熵系数 + 概率自适应平滑剪切"""

    def _init_config(self):
        super()._init_config()
        self.smooth_clip_alpha = self.config.get('smooth_clip_alpha', 5.0)
        self.target_entropy = self.config.get(
            'target_entropy', float(-np.log(1.0 / self.action_dim))
        )
        self.entropy_lr = self.config.get('entropy_lr', 0.02)
        self.dynamic_clip = self.config.get('dynamic_clip', True)
        self.clip_beta = self.config.get('clip_beta', 0.5)
        self.entropy_coef_min = self.config.get('entropy_coef_min', 0.001)
        self.entropy_coef_max = self.config.get('entropy_coef_max', 0.05)

    def _smooth_clip_surrogate(self, ratio, advantages, action_probs):
        eps = torch.full_like(ratio, self.clip_epsilon)
        if self.dynamic_clip:
            eps = eps * (1.0 + self.clip_beta * (1.0 - action_probs))

        lower = 1.0 - eps
        upper = 1.0 + eps
        excess_abs = (ratio - 1.0).abs()
        clip_weight = torch.sigmoid(self.smooth_clip_alpha * (excess_abs - eps))
        ratio_smooth = ratio * (1.0 - clip_weight) + torch.clamp(ratio, lower, upper) * clip_weight
        return -(ratio_smooth * advantages).mean()

    def _update_entropy_coef(self, batch_entropy):
        error = self.target_entropy - float(batch_entropy)
        self.entropy_coef = float(np.clip(
            self.entropy_coef + self.entropy_lr * error,
            self.entropy_coef_min,
            self.entropy_coef_max,
        ))

    def update(self):
        if len(self.memory) < self.batch_size:
            return None

        print(f"DPPO更新: 经验池大小={len(self.memory)}, 批次大小={self.batch_size}")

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
                batch_action_probs = probs.gather(1, batch_actions.unsqueeze(1)).squeeze(1)

                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                policy_loss = self._smooth_clip_surrogate(ratio, batch_advantages, batch_action_probs)
                value_loss = F.mse_loss(batch_values.squeeze(-1), batch_returns)
                batch_entropy = action_dist.entropy().mean()
                entropy_loss = -batch_entropy
                total_loss = (
                    policy_loss
                    + self.value_coef * value_loss
                    + self.entropy_coef * entropy_loss
                )

                self.optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.max_grad_norm)
                self.optimizer.step()
                self._update_entropy_coef(batch_entropy)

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
            'entropy_coef': self.entropy_coef,
            'total_steps': self.total_steps,
            'epoch': self.epoch,
            'avg_reward': float(np.mean(rewards)) if len(rewards) > 0 else 0.0,
            'algorithm': 'dppo',
        }
        print(
            f"DPPO更新完成: 策略损失={loss_info['policy_loss']:.4f}, "
            f"价值损失={loss_info['value_loss']:.4f}, "
            f"熵系数={self.entropy_coef:.4f}"
        )
        return loss_info

    def get_stats(self):
        stats = super().get_stats()
        stats['algorithm'] = 'dppo'
        stats['entropy_coef'] = self.entropy_coef
        return stats
