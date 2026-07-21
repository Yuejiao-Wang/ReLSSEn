# DQN / DoubleDQN agents with attention state encoder (compatible with ActionSelector)
import random
from collections import deque, namedtuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from .ContextualBandit import AttentionFeatureEncoder, HybridFeatureEncoder, MLPFeatureEncoder
from .PPO import RunningMeanStd

Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done'])


class QNetwork(nn.Module):
    def __init__(self, feature_encoder, action_dim=3):
        super().__init__()
        self.encoder = feature_encoder
        self.q_head = nn.Sequential(
            nn.Linear(feature_encoder.out_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, x):
        return self.q_head(self.encoder(x))


class DQNAgent:
    """DQN / DoubleDQN for 3-way mining strategy selection."""

    def __init__(self, state_dim, action_dim=3, config=None, double_dqn=False):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config or {}
        self.double_dqn = bool(double_dqn or self.config.get('double_dqn', False))
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.gamma = float(self.config.get('gamma', 0.95))
        self.lr = float(self.config.get('lr', 1e-4))
        self.batch_size = int(self.config.get('batch_size', 16))
        self.memory_capacity = int(self.config.get('memory_capacity', 5000))
        self.target_update_freq = int(self.config.get('target_update_freq', 20))
        self.epsilon_start = float(self.config.get('epsilon_start', 0.9))
        self.epsilon_end = float(self.config.get('epsilon_end', 0.05))
        self.epsilon_decay = float(self.config.get('epsilon_decay', 0.99))
        self.max_grad_norm = float(self.config.get('max_grad_norm', 1.0))

        self.global_dim = int(self.config.get('global_dim', 16))
        self.pair_dim = int(self.config.get('pair_dim', 0))
        self.num_pairs = int(self.config.get('num_pairs', 0))
        hidden_dims = tuple(self.config.get('hidden_dims', [256, 128]))

        if self.num_pairs > 0 and self.pair_dim > 0:
            encoder = AttentionFeatureEncoder(
                global_dim=self.global_dim,
                pair_dim=self.pair_dim,
                num_pairs=self.num_pairs,
                hidden_dims=hidden_dims,
            )
        elif self.pair_dim > 0:
            encoder = HybridFeatureEncoder(
                global_dim=self.global_dim,
                pair_dim=self.pair_dim,
                hidden_dims=hidden_dims,
            )
        else:
            encoder = MLPFeatureEncoder(state_dim=state_dim, hidden_dims=hidden_dims)

        self.q_network = QNetwork(encoder, action_dim=action_dim).to(self.device)
        # separate encoder copy for target
        if self.num_pairs > 0 and self.pair_dim > 0:
            tgt_enc = AttentionFeatureEncoder(
                global_dim=self.global_dim, pair_dim=self.pair_dim,
                num_pairs=self.num_pairs, hidden_dims=hidden_dims,
            )
        elif self.pair_dim > 0:
            tgt_enc = HybridFeatureEncoder(
                global_dim=self.global_dim, pair_dim=self.pair_dim, hidden_dims=hidden_dims,
            )
        else:
            tgt_enc = MLPFeatureEncoder(state_dim=state_dim, hidden_dims=hidden_dims)
        self.target_network = QNetwork(tgt_enc, action_dim=action_dim).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.lr)
        self.loss_fn = nn.SmoothL1Loss()
        self.memory = deque(maxlen=self.memory_capacity)
        self.state_rms = RunningMeanStd(shape=(state_dim,))
        self.total_steps = 0
        self.epsilon = self.epsilon_start
        self.action_definitions = {
            0: {'name': '简单负样本', 'strategy': 'easy'},
            1: {'name': '中等负样本', 'strategy': 'medium'},
            2: {'name': '困难负样本', 'strategy': 'hard'},
        }
        kind = 'DoubleDQN' if self.double_dqn else 'DQN'
        print(f"创建{kind}: 状态={state_dim}维, 动作={action_dim}档, ε={self.epsilon_start}")

    def normalize_state(self, state, update_stats=True):
        if isinstance(state, torch.Tensor):
            state_np = state.detach().cpu().numpy()
        else:
            state_np = np.asarray(state, dtype=np.float32)
        state_np = state_np.flatten().astype(np.float32)
        if update_stats:
            self.state_rms.update(state_np)
        if self.state_rms.count > 20:
            return self.state_rms.normalize(state_np)
        return state_np

    def select_action(self, state, training=True, action_prior=None, prior_weight=0.0):
        state_np = self.normalize_state(state)
        state_tensor = torch.FloatTensor(state_np).unsqueeze(0).to(self.device)

        with torch.no_grad():
            q_values = self.q_network(state_tensor).squeeze(0)
            probs = F.softmax(q_values, dim=-1)
            if action_prior is not None:
                prior = torch.FloatTensor(action_prior).to(self.device)
                prior = prior / prior.sum()
                probs = (1.0 - prior_weight) * probs + prior_weight * prior
                probs = probs / probs.sum()

            if training and random.random() < self.epsilon:
                action = random.randint(0, self.action_dim - 1)
                action_type = 'explore'
            else:
                action = int(torch.argmax(probs).item())
                action_type = 'exploit'

        probs_np = probs.detach().cpu().numpy()
        q_np = q_values.detach().cpu().numpy()
        value = float(q_np[action])
        log_prob = float(np.log(max(probs_np[action], 1e-8)))
        action_def = self.action_definitions.get(action, {'name': f'策略{action}', 'strategy': 'medium'})
        action_info = {
            'action': action,
            'action_name': action_def['name'],
            'strategy': action_def['strategy'],
            'log_prob': log_prob,
            'value': value,
            'probs': probs_np.tolist(),
            'q_values': q_np.tolist(),
            'action_type': action_type,
            'epsilon': self.epsilon,
        }
        return action, log_prob, value, probs_np, action_info

    def store_experience(self, state, action, log_prob, value, reward, next_state, done):
        self.memory.append(Experience(
            state=self.normalize_state(state, update_stats=True),
            action=int(action),
            reward=float(reward),
            next_state=self.normalize_state(next_state, update_stats=True),
            done=bool(done),
        ))

    def train_step(self):
        if len(self.memory) < self.batch_size:
            return None

        batch = random.sample(self.memory, self.batch_size)
        states = torch.FloatTensor(np.stack([e.state for e in batch])).to(self.device)
        actions = torch.LongTensor([e.action for e in batch]).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor([e.reward for e in batch]).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(np.stack([e.next_state for e in batch])).to(self.device)
        dones = torch.FloatTensor([float(e.done) for e in batch]).unsqueeze(1).to(self.device)

        current_q = self.q_network(states).gather(1, actions)
        with torch.no_grad():
            if self.double_dqn:
                next_actions = self.q_network(next_states).argmax(dim=1, keepdim=True)
                next_q = self.target_network(next_states).gather(1, next_actions)
            else:
                next_q = self.target_network(next_states).max(dim=1, keepdim=True)[0]
            target_q = rewards + self.gamma * next_q * (1.0 - dones)

        loss = self.loss_fn(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), self.max_grad_norm)
        self.optimizer.step()

        self.total_steps += 1
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        if self.total_steps % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        return float(loss.item())

    def update(self, *args, **kwargs):
        # PPO-like: update() with no args after store_experience
        if not args:
            loss = self.train_step()
            return {'loss': loss, 'epsilon': self.epsilon, 'memory_size': len(self.memory)}
        # bandit-like: update(state, action_info, reward, next_state, done)
        state, action_info, reward, next_state, done = args[:5]
        action = action_info['action'] if isinstance(action_info, dict) else int(action_info)
        self.store_experience(
            state=state,
            action=action,
            log_prob=action_info.get('log_prob', 0.0) if isinstance(action_info, dict) else 0.0,
            value=action_info.get('value', 0.0) if isinstance(action_info, dict) else 0.0,
            reward=reward,
            next_state=next_state,
            done=done,
        )
        loss = self.train_step()
        return {'loss': loss, 'epsilon': self.epsilon, 'memory_size': len(self.memory)}

    def get_action_definition(self, action_idx):
        return self.action_definitions.get(int(action_idx))

    def get_stats(self):
        return {
            'total_steps': self.total_steps,
            'memory_size': len(self.memory),
            'epsilon': self.epsilon,
            'double_dqn': self.double_dqn,
            'algorithm': 'double_dqn' if self.double_dqn else 'dqn',
        }

    def save(self, path):
        torch.save({
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'total_steps': self.total_steps,
            'epsilon': self.epsilon,
            'double_dqn': self.double_dqn,
            'config': self.config,
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.q_network.load_state_dict(ckpt['q_network'])
        self.target_network.load_state_dict(ckpt['target_network'])
        self.optimizer.load_state_dict(ckpt['optimizer'])
        self.total_steps = ckpt.get('total_steps', 0)
        self.epsilon = ckpt.get('epsilon', self.epsilon_end)
        self.double_dqn = ckpt.get('double_dqn', self.double_dqn)


class DoubleDQNAgent(DQNAgent):
    def __init__(self, state_dim, action_dim=3, config=None):
        cfg = dict(config or {})
        cfg['double_dqn'] = True
        super().__init__(state_dim, action_dim=action_dim, config=cfg, double_dqn=True)
