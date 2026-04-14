import sys
import os
import numpy as np
import torch

# 确保可以从任意目录运行
sys.path.insert(0, os.path.dirname(__file__))

from config import Config
from env import TaskOffloadEnv
from agent import APPOAgent, ReplayBuffer
from baselines import greedy, heft, round_robin


def train():
    cfg = Config()
    env = TaskOffloadEnv(cfg)
    agent = APPOAgent(cfg)
    buffer = ReplayBuffer()

    reward_history = []
    loss_history = []

    print("=" * 60)
    print("A-PPO 训练开始")
    print(f"  任务数 N={cfg.N}, 总迭代 K={cfg.K}, 批大小={cfg.batch_size}")
    print("=" * 60)

    for iteration in range(cfg.K):
        state = env.reset()                                         # (N, 4)
        state_tensor = torch.FloatTensor(state).unsqueeze(0)       # (1, N, 4)

        # 采样阶段：用 actor_old 生成动作
        with torch.no_grad():
            actions, log_probs = agent.actor_old(state_tensor)     # (1,N), (1,N)

        actions_np = actions[0].cpu().numpy()
        reward, _, done = env.step(actions_np)

        buffer.store(state_tensor, actions, log_probs, reward, done)

        # 每 batch_size 步或到达末尾时更新
        if len(buffer) >= cfg.batch_size or iteration == cfg.K - 1:
            loss = agent.update(buffer)
            buffer.clear()
            loss_history.append(loss)

        reward_history.append(reward)

        if iteration % cfg.log_interval == 0:
            window = reward_history[-cfg.log_interval:]
            avg_reward = np.mean(window)
            avg_loss = np.mean(loss_history[-5:]) if loss_history else float("nan")
            print(f"Iter {iteration:4d} | Avg Reward: {avg_reward:10.4f} | Loss: {avg_loss:.4f}")

    print("\n训练完成！")

    # ------------------------------------------------------------------ #
    # 基线对比（固定一个场景评测）
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 60)
    print("基线对比（单场景）")
    print("=" * 60)

    state = env.reset()
    tasks = state
    state_tensor = torch.FloatTensor(state).unsqueeze(0)

    results = {}

    for name, fn in [("Greedy", greedy), ("HEFT", heft), ("RoundRobin", round_robin)]:
        _, cost = fn(tasks, env)
        results[name] = cost
        print(f"{name:12s}: cost = {cost:.6f}")

    # A-PPO 推断
    agent.actor.eval()
    with torch.no_grad():
        appo_actions, _ = agent.actor(state_tensor)
    appo_actions_np = appo_actions[0].cpu().numpy()
    reward_appo, _, _ = env.step(appo_actions_np)
    appo_cost = -reward_appo
    results["A-PPO"] = appo_cost
    print(f"{'A-PPO':12s}: cost = {appo_cost:.6f}")

    print("\n--- 相对 Greedy 的成本改善 ---")
    greedy_cost = results["Greedy"]
    for name, cost in results.items():
        if name != "Greedy":
            improve = (greedy_cost - cost) / greedy_cost * 100
            print(f"  {name:12s}: {improve:+.2f}%")

    return reward_history


if __name__ == "__main__":
    train()
