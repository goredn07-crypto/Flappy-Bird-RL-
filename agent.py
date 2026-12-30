import os
import random

import numpy as np
import torch
import torch.nn as nn


class DQN(nn.Module):
    """Dueling Q-network (12 -> 128 -> 128) splitting into Value V(s) and Advantage A(s, a)."""

    def __init__(self, state_dim: int = 12, action_dim: int = 2) -> None:
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.value_head = nn.Linear(128, 1)
        self.advantage_head = nn.Linear(128, action_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature(x)
        value = self.value_head(features)
        advantage = self.advantage_head(features)
        return value + (advantage - advantage.mean(dim=1, keepdim=True))


class PrioritizedReplayBuffer:
    """Fixed-capacity SumTree Prioritized Experience Replay buffer with IS weights."""

    def __init__(
        self,
        capacity: int = 50_000,
        state_dim: int = 12,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_end: float = 1.0,
        beta_steps: int = 100_000,
        eps: float = 1e-5,
    ) -> None:
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta_start
        self.beta_end = beta_end
        self.beta_increment = (beta_end - beta_start) / max(1, beta_steps)
        self.eps = eps

        self.tree_cap = 1 << (capacity - 1).bit_length()
        self.tree = np.zeros(2 * self.tree_cap, dtype=np.float64)

        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)

        self.pos = 0
        self.size = 0
        self.max_priority = 1.0

    def _set_priority(self, data_idx: int, priority: float) -> None:
        node = data_idx + self.tree_cap
        self.tree[node] = priority
        node //= 2
        while node >= 1:
            self.tree[node] = self.tree[2 * node] + self.tree[2 * node + 1]
            node //= 2

    def _get_leaf(self, s: float) -> tuple[int, float]:
        node = 1
        while node < self.tree_cap:
            left = 2 * node
            right = left + 1
            if self.tree[left] > 0.0 and (s <= self.tree[left] or self.tree[right] == 0.0):
                node = left
            else:
                s -= self.tree[left]
                node = right
        data_idx = min(node - self.tree_cap, self.size - 1)
        return data_idx, float(self.tree[data_idx + self.tree_cap])

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        idx = self.pos
        self.states[idx] = np.asarray(state, dtype=np.float32)
        self.actions[idx] = int(action)
        self.rewards[idx] = float(reward)
        self.next_states[idx] = np.asarray(next_state, dtype=np.float32)
        self.dones[idx] = float(done)

        self.size = min(self.size + 1, self.capacity)
        self.pos = (self.pos + 1) % self.capacity
        self._set_priority(idx, self.max_priority ** self.alpha)

    def sample(self, batch_size: int):
        total = float(self.tree[1])
        indices = np.empty(batch_size, dtype=np.int64)
        priorities = np.empty(batch_size, dtype=np.float64)

        segment = total / batch_size
        for i in range(batch_size):
            low = segment * i
            high = segment * (i + 1)
            s = random.uniform(low, high) if high > low else random.uniform(0.0, max(total, 1e-12))
            idx, prio = self._get_leaf(s)
            indices[i] = idx
            priorities[i] = max(prio, 1e-12)

        self.beta = min(self.beta_end, self.beta + self.beta_increment)
        probs = priorities / max(total, 1e-12)
        weights = (self.size * probs) ** (-self.beta)
        weights = (weights / weights.max()).astype(np.float32)

        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.dones[indices],
            indices,
            weights,
        )

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray) -> None:
        priorities = np.abs(td_errors) + self.eps
        self.max_priority = max(self.max_priority, float(priorities.max()))
        for idx, prio in zip(indices, priorities):
            self._set_priority(int(idx), float(prio) ** self.alpha)

    def __len__(self) -> int:
        return self.size


class DQNAgent:
    """Dueling Double DQN agent with PER, soft target updates, and grad clipping."""

    def __init__(
        self,
        state_dim: int = 12,
        action_dim: int = 2,
        lr: float = 1e-3,
        gamma: float = 0.99,
        tau: float = 0.005,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.996,
        buffer_capacity: int = 50_000,
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        self.policy_net = DQN(state_dim, action_dim).to(self.device)
        self.target_net = DQN(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss(reduction="none")
        self.memory = PrioritizedReplayBuffer(capacity=buffer_capacity, state_dim=state_dim)

    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            return self.policy_net(state_t).squeeze(0).cpu().numpy()

    def select_action(self, state: np.ndarray, epsilon: float | None = None) -> int:
        eps = self.epsilon if epsilon is None else epsilon
        if random.random() < eps:
            return random.randrange(self.action_dim)
        return int(np.argmax(self.get_q_values(state)))

    def learn(self, batch_size: int = 64) -> float | None:
        if len(self.memory) < batch_size:
            return None

        states, actions, rewards, next_states, dones, indices, weights = self.memory.sample(batch_size)
        states_t = torch.as_tensor(states, device=self.device)
        actions_t = torch.as_tensor(actions, device=self.device).unsqueeze(1)
        rewards_t = torch.as_tensor(rewards, device=self.device)
        next_states_t = torch.as_tensor(next_states, device=self.device)
        dones_t = torch.as_tensor(dones, device=self.device)
        weights_t = torch.as_tensor(weights, device=self.device)

        q_values = self.policy_net(states_t).gather(1, actions_t).squeeze(1)

        with torch.no_grad():
            next_actions = self.policy_net(next_states_t).argmax(dim=1, keepdim=True)
            next_q = self.target_net(next_states_t).gather(1, next_actions).squeeze(1)
            target_q = rewards_t + (1.0 - dones_t) * self.gamma * next_q

        td_errors = q_values - target_q
        loss = (weights_t * self.loss_fn(q_values, target_q)).mean()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        with torch.no_grad():
            for target_p, policy_p in zip(self.target_net.parameters(), self.policy_net.parameters()):
                target_p.lerp_(policy_p, self.tau)

        self.memory.update_priorities(indices, td_errors.detach().cpu().numpy())
        return float(loss.item())

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def save(self, path: str, **metadata) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        checkpoint = {
            "policy_net": self.policy_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": float(self.epsilon),
            "per_beta": float(self.memory.beta),
            **metadata,
        }
        torch.save(checkpoint, path)

    def load(self, path: str) -> dict:
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.policy_net.load_state_dict(checkpoint["policy_net"])
        target_state = checkpoint.get("target_net", checkpoint["policy_net"])
        self.target_net.load_state_dict(target_state)
        if "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        if "epsilon" in checkpoint:
            self.epsilon = float(checkpoint["epsilon"])
        if "per_beta" in checkpoint:
            self.memory.beta = float(checkpoint["per_beta"])
        return checkpoint
