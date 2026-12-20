"""
agent.py – Minimal Deep Q-Network agent.

Architecture: two hidden layers (64 units each, ReLU) → Q-values for 3 actions.
Uses experience replay and a target network for stability.
"""

import numpy as np
import random
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim


# ---------------------------------------------------------------------------
# Q-Network
# ---------------------------------------------------------------------------
class QNetwork(nn.Module):
    def __init__(self, n_obs: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_obs, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# Replay buffer
# ---------------------------------------------------------------------------
class ReplayBuffer:
    def __init__(self, capacity: int = 10_000):
        self.buf = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buf.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buf, batch_size)
        s, a, r, ns, d = zip(*batch)
        return (
            torch.tensor(np.array(s),  dtype=torch.float32),
            torch.tensor(a,            dtype=torch.long),
            torch.tensor(r,            dtype=torch.float32),
            torch.tensor(np.array(ns), dtype=torch.float32),
            torch.tensor(d,            dtype=torch.float32),
        )

    def __len__(self):
        return len(self.buf)


# ---------------------------------------------------------------------------
# DQN Agent
# ---------------------------------------------------------------------------
class DQNAgent:
    def __init__(
        self,
        n_obs:        int   = 7,
        n_actions:    int   = 3,
        lr:           float = 5e-4,
        gamma:        float = 0.99,
        eps_start:    float = 1.0,
        eps_end:      float = 0.02,
        eps_decay:    float = 0.995,   # multiplied each episode
        batch_size:   int   = 128,
        tau:          float = 0.005,   # soft target-net update rate (per learn step)
        buffer_cap:   int   = 100_000,
        hidden:       int   = 128,
    ):
        self.n_actions    = n_actions
        self.gamma        = gamma
        self.eps          = eps_start
        self.eps_end      = eps_end
        self.eps_decay    = eps_decay
        self.batch_size   = batch_size
        self.tau          = tau

        self.policy_net = QNetwork(n_obs, n_actions, hidden)
        self.target_net = QNetwork(n_obs, n_actions, hidden)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.buffer    = ReplayBuffer(buffer_cap)
        self.episode   = 0

    # ------------------------------------------------------------------
    def select_action(self, state: np.ndarray) -> int:
        """ε-greedy action selection."""
        if random.random() < self.eps:
            return random.randrange(self.n_actions)
        with torch.no_grad():
            q = self.policy_net(torch.tensor(state, dtype=torch.float32))
            return int(q.argmax())

    # ------------------------------------------------------------------
    def store(self, state, action, reward, next_state, done):
        self.buffer.push(state, action, reward, next_state, done)

    # ------------------------------------------------------------------
    def learn(self):
        """One gradient step; call after every env step."""
        if len(self.buffer) < self.batch_size:
            return None

        s, a, r, ns, d = self.buffer.sample(self.batch_size)

        # Current Q values
        q_values = self.policy_net(s).gather(1, a.unsqueeze(1)).squeeze(1)

        # Double DQN target: policy net picks the action, target net scores it
        with torch.no_grad():
            next_a    = self.policy_net(ns).argmax(1, keepdim=True)
            next_q    = self.target_net(ns).gather(1, next_a).squeeze(1)
            q_targets = r + self.gamma * next_q * (1 - d)

        loss = nn.SmoothL1Loss()(q_values, q_targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()

        # Soft target update
        with torch.no_grad():
            for tp, pp in zip(self.target_net.parameters(), self.policy_net.parameters()):
                tp.lerp_(pp, self.tau)
        return loss.item()

    # ------------------------------------------------------------------
    def end_episode(self):
        """Call at the end of each episode to decay ε."""
        self.episode += 1
        self.eps = max(self.eps_end, self.eps * self.eps_decay)

    # ------------------------------------------------------------------
    def save(self, path: str = "dino_agent.pth"):
        torch.save(self.policy_net.state_dict(), path)
        print(f"[Agent] Saved to {path}")

    def load(self, path: str = "dino_agent.pth"):
        self.policy_net.load_state_dict(torch.load(path))
        self.target_net.load_state_dict(self.policy_net.state_dict())
        print(f"[Agent] Loaded from {path}")
