import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque, namedtuple

# 定义经验回放缓冲区中的经验元组
Experience = namedtuple('Experience',
                        ['state', 'action', 'reward', 'next_state', 'done'])

class DQNNetworkWithReduction(nn.Module):
    """带降维的DQN网络"""

    def __init__(self, state_dim, action_dim, hidden_dims=[512, 256, 128],
                 reduction_dim=256, dropout_rate=0.1):
        super().__init__()

        # 第一步：降维层（将100万维降到可管理的大小）
        self.reduction = nn.Sequential(
            nn.Linear(state_dim, reduction_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )

        # 第二步：正常的DQN网络
        layers = []
        prev_dim = reduction_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, action_dim))
        self.network = nn.Sequential(*layers)

        # 初始化
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # 对小维度的层使用正常初始化
                if m.in_features < 10000:
                    nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                else:
                    # 对大维度的降维层使用较小的初始化
                    nn.init.normal_(m.weight, mean=0, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # 降维
        x = self.reduction(x)
        # 正常网络
        return self.network(x)

class DQNNetwork(nn.Module):
    """DQN网络 - 处理高维状态并输出Q值"""

    def __init__(self, state_dim, action_dim, hidden_dims):
        super(DQNNetwork, self).__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim

        # 构建网络层
        layers = []
        prev_dim = state_dim

        for i, hidden_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.1))
            prev_dim = hidden_dim

        # 输出层
        layers.append(nn.Linear(prev_dim, action_dim))

        self.network = nn.Sequential(*layers)

        # 初始化权重
        self._initialize_weights()

    def _initialize_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is None:
                    nn.init.constant_(m.bias, 0.1)

    def forward(self, state):
        """前向传播"""
        return self.network(state)

class DQNAgent:
    """DQN智能体核心"""

    def __init__(self, state_dim, action_dim=3, config=None):
        self.state_dim = state_dim
        self.action_dim = action_dim

        # 配置参数
        self.config = config or {}

        # 初始化配置
        self._init_config()

        # 设备
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # # 网络初始化
        self._init_networks()

        # 经验回放缓冲区
        self.memory = deque(maxlen=self.memory_capacity)

        # 训练状态
        self.total_steps = 0
        self.epsilon = self.epsilon_start

        # 策略定义
        self.action_definitions = self._create_action_definitions(action_dim)

    def _create_action_definitions(self, action_dim):
        """根据动作维度创建动作定义"""
        if action_dim == 3:
            # 原始3动作定义
            return {
                0: {'name': '保守', 'select_ratio': 0.3, 'ideal_hard_ratio': 0.2},
                1: {'name': '平衡', 'select_ratio': 0.3, 'ideal_hard_ratio': 0.5},
                2: {'name': '积极', 'select_ratio': 0.3, 'ideal_hard_ratio': 0.7}
            }
        elif action_dim == 8:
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
                if i == 0:
                    definitions[i] = {'name': '保守', 'select_ratio': 0.3, 'ideal_hard_ratio': 0.2}
                elif i == action_dim - 1:
                    definitions[i] = {'name': '积极', 'select_ratio': 0.3, 'ideal_hard_ratio': 0.8}
                else:
                    # 中间动作：从保守到积极的过渡
                    ratio = i / (action_dim - 1)
                    definitions[i] = {
                        'name': f'策略{i}',
                        'select_ratio': 0.3,
                        'ideal_hard_ratio': 0.2 + ratio * 0.6
                    }
            return definitions

    def _init_config(self):
        """初始化配置参数"""
        self.gamma = self.config.get('gamma', 0.95)
        self.lr = self.config.get('lr', 1e-4)
        self.batch_size = self.config.get('batch_size', 64)
        self.memory_capacity = self.config.get('memory_capacity', 10000)
        self.target_update_freq = self.config.get('target_update_freq', 100)
        self.epsilon_start = self.config.get('epsilon_start', 1.0)
        self.epsilon_end = self.config.get('epsilon_end', 0.01)
        self.epsilon_decay = self.config.get('epsilon_decay', 0.995)
        self.hidden_dims = self.config.get('hidden_dims', [64, 32])

    def _init_networks(self):
        # """1.初始化Q网络和目标网络"""
        self.q_network = DQNNetwork(
            self.state_dim,
            self.action_dim,
            self.hidden_dims
        ).to(self.device)

        self.target_network = DQNNetwork(
            self.state_dim,
            self.action_dim,
            self.hidden_dims
        ).to(self.device)

        # 2.带降维的DQN网络
        # self.q_network = DQNNetworkWithReduction(
        #     self.state_dim,
        #     self.action_dim,
        #     reduction_dim=256,  # 降到256维
        #     hidden_dims=[128, 64]
        # ).to(self.device)
        # self.target_network = DQNNetworkWithReduction(
        #     self.state_dim,
        #     self.action_dim,
        #     reduction_dim=256,  # 降到256维
        #     hidden_dims=[128, 64]
        # ).to(self.device

        print(f"创建DQN网络: 输入={self.state_dim:,}, 隐藏层={self.hidden_dims}")  # 超高维状态可通过很多方法降维

        # 设置为训练模式
        self.q_network.train()
        self.target_network.load_state_dict(self.q_network.state_dict())  # 目标网络复制主网络参数
        self.target_network.eval() # 目标网络始终在评估模式

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.lr)
        self.loss_fn = nn.MSELoss()

    def update_epsilon(self):
        """更新探索率"""
        self.epsilon = max(self.epsilon_end,
                           self.epsilon * self.epsilon_decay)
        return self.epsilon

    def select_action(self, state, training=True):
        """选择动作"""
        # 确保状态是合适的格式
        if isinstance(state, np.ndarray):
            state = np.array(state, dtype=np.float32)
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        elif isinstance(state, torch.Tensor):
            state_tensor = state.unsqueeze(0).to(self.device)
        else:
            raise ValueError(f"Unsupported state type: {type(state)}")

        # 计算Q值
        with torch.no_grad():
            self.q_network.eval()  # 评估模式用于推理
            q_values = self.q_network(state_tensor)
            self.q_network.train()  # 切换回训练模式

        q_values_np = q_values.cpu().numpy().flatten()

        # 选择动作
        if training and random.random() < self.epsilon:
            action = random.randint(0, self.action_dim - 1)
            action_type = 'explore'
        else:
            action = np.argmax(q_values_np)
            action_type = 'exploit'

        # 确保动作在有效范围内
        action = int(action) % self.action_dim
        # 获取动作定义，如果不存在则使用默认
        action_def = self.action_definitions.get(action, {'name': f'策略{action}', 'select_ratio': 0.3,
                                                          'ideal_hard_ratio': 0.5})

        action_info = {
            'action': action,
            'action_name': action_def['name'],
            'q_values': q_values_np,
            'action_type': action_type,
            'epsilon': self.epsilon
        }
        # print(f"epsilon: {self.epsilon}")
        # print(f"action_type: {action_type}")
        return action, q_values, action_info

    def store_experience(self, state, action, reward, next_state, done):
        """存储经验"""
        # 确保状态是numpy数组，避免存储带梯度的tensor
        if isinstance(state, torch.Tensor):
            state = state.detach().cpu().numpy()
        if isinstance(next_state, torch.Tensor):
            next_state = next_state.detach().cpu().numpy()

        experience = Experience(state, action, reward, next_state, done)
        self.memory.append(experience)

    def train_step(self):
        """执行一步DQN训练"""
        if len(self.memory) < self.batch_size:
            return None

        # 采样批次
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        # 高效转换为numpy数组
        states_np = np.stack(states, axis=0).astype(np.float32)
        next_states_np = np.stack(next_states, axis=0).astype(np.float32)  # (16, 614700)

        # 转换为tensor
        states_tensor = torch.from_numpy(states_np).to(self.device)
        next_states_tensor = torch.from_numpy(next_states_np).to(self.device)
        actions_tensor = torch.tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
        rewards_tensor = torch.tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        dones_tensor = torch.tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        # 确保网络在训练模式
        self.q_network.train()
        # 计算当前Q值
        current_q_values = self.q_network(states_tensor)
        # 选择动作对应的Q值
        selected_q_values = current_q_values.gather(1, actions_tensor) # selected_q_values.requires_grad=False

        # 计算目标Q值
        with torch.no_grad():
            self.target_network.eval()  # 目标网络始终在评估模式
            next_q_values = self.target_network(next_states_tensor)
            max_next_q = next_q_values.max(1)[0].unsqueeze(1)
            target_q_values = rewards_tensor + self.gamma * max_next_q * (1 - dones_tensor)

        # 计算损失
        loss = self.loss_fn(selected_q_values, target_q_values)

        # 优化
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0) # 梯度裁剪
        self.optimizer.step()

        # 更新步数
        self.total_steps += 1
        self.update_epsilon()

        # 定期更新目标网络
        if self.total_steps % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        return loss.item()

    def update(self, state, action, reward, next_state, done=False):
        """更新智能体"""
        self.store_experience(state, action, reward, next_state, done)
        loss = self.train_step()
        return loss

    def get_action_definition(self, action_idx):
        """获取动作定义"""
        return self.action_definitions.get(action_idx)

    def get_stats(self):
        """获取统计信息"""
        return {
            'total_steps': self.total_steps,
            'memory_size': len(self.memory),
            'epsilon': self.epsilon,
            'batch_size': self.batch_size
        }

    def save(self, path):
        """保存模型"""
        torch.save({
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'total_steps': self.total_steps,
            'epsilon': self.epsilon,
            'config': self.config
        }, path)

    def load(self, path):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.total_steps = checkpoint['total_steps']
        self.epsilon = checkpoint['epsilon']