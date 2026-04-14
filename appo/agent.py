import torch
import torch.nn as nn
import numpy as np
from typing import Dict

from config import Config
from model import AttentionActor, CriticMLP


class ReplayBuffer:
    """单步 episode 经验缓冲区"""

    def __init__(self):
        self.states = []
        self.actions = []
        self.log_probs_old = []
        self.rewards = []
        self.dones = []

    def store(self, state, action, log_prob, reward, done):
        self.states.append(state)
        self.actions.append(action)
        self.log_probs_old.append(log_prob)
        self.rewards.append(reward)
        self.dones.append(done)

    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.log_probs_old.clear()
        self.rewards.clear()
        self.dones.clear()

    def get(self) -> Dict[str, torch.Tensor]:
        return {
            "states": torch.cat(self.states, dim=0),            # (T, N, 4)
            "actions": torch.cat(self.actions, dim=0),           # (T, N)
            "log_probs_old": torch.cat(self.log_probs_old, dim=0),  # (T, N)
            "rewards": torch.tensor(self.rewards, dtype=torch.float32),  # (T,)
            "dones": torch.tensor(self.dones, dtype=torch.float32),      # (T,)
        }

    def __len__(self):
        return len(self.rewards)


class APPOAgent:
    def __init__(self, cfg: Config):
        self.cfg = cfg

        self.actor = AttentionActor(cfg)
        self.actor_old = AttentionActor(cfg)
        self.critic = CriticMLP(cfg)

        # 同步初始权重
        self.actor_old.load_state_dict(self.actor.state_dict())
        self.actor_old.eval()

        # 共用一个优化器
        params = list(self.actor.parameters()) + list(self.critic.parameters())
        self.optimizer = torch.optim.Adam(params, lr=cfg.lr)

    def compute_gae(self, rewards: torch.Tensor, values: torch.Tensor,
                    dones: torch.Tensor) -> tuple:
        """
        单步 episode 下 GAE 退化为 advantage = reward - V(state)。
        通用实现支持多步缓冲区。
        rewards: (T,)
        values:  (T, 1)
        dones:   (T,)
        返回: advantages (T, 1), returns (T, 1)
        """
        T = len(rewards)
        advantages = torch.zeros(T, 1)
        returns = torch.zeros(T, 1)

        # 单步 episode：done=True，next_value=0
        gae = 0.0
        for t in reversed(range(T)):
            next_value = 0.0 if dones[t] else (values[t + 1].item() if t + 1 < T else 0.0)
            delta = rewards[t] + self.cfg.gamma * next_value * (1 - dones[t]) - values[t].item()
            gae = delta + self.cfg.gamma * self.cfg.gae_lambda * (1 - dones[t]) * gae
            advantages[t, 0] = gae
            returns[t, 0] = gae + values[t].item()

        return advantages, returns

    def update(self, buffer: ReplayBuffer):
        """PPO 更新"""
        data = buffer.get()
        states = data["states"]             # (T, N, 4)
        actions = data["actions"]           # (T, N)
        log_probs_old = data["log_probs_old"]  # (T, N)
        rewards = data["rewards"]           # (T,)
        dones = data["dones"]               # (T,)

        T = states.shape[0]
        cfg = self.cfg

        # 计算当前状态价值
        with torch.no_grad():
            values = self.critic(states.view(T, -1))   # (T, 1)

        # GAE
        advantages, returns = self.compute_gae(rewards, values, dones)
        # 标准化 advantage（提升稳定性）
        adv_mean = advantages.mean()
        adv_std = advantages.std() + 1e-8
        advantages = (advantages - adv_mean) / adv_std

        loss_history = []

        for epoch in range(cfg.ppo_epochs):
            # 重新计算 log_probs 和 entropy
            log_probs_new, entropy = self.actor.evaluate(states, actions)  # (T, N), (T, N)

            # ratio：对任务维度取均值，聚合为 (T, 1)
            ratio = torch.exp(log_probs_new - log_probs_old.detach())     # (T, N)
            ratio_mean = ratio.mean(dim=1, keepdim=True)                   # (T, 1)

            surr1 = ratio_mean * advantages
            surr2 = torch.clamp(ratio_mean, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * advantages
            actor_loss = -torch.min(surr1, surr2).mean()

            # Critic 损失
            values_new = self.critic(states.view(T, -1))                   # (T, 1)
            critic_loss = 0.5 * nn.functional.mse_loss(values_new, returns.detach())

            loss = actor_loss + critic_loss

            self.optimizer.zero_grad()
            loss.backward()
            # 梯度裁剪防止梯度爆炸
            nn.utils.clip_grad_norm_(
                list(self.actor.parameters()) + list(self.critic.parameters()),
                max_norm=0.5
            )
            self.optimizer.step()
            loss_history.append(loss.item())

        # 内层 epochs 结束后同步旧网络
        self.actor_old.load_state_dict(self.actor.state_dict())
        self.actor_old.eval()

        return np.mean(loss_history)
