---
name: A-PPO 实现计划
description: 基于设计文档的 A-PPO 算法逐步实现计划，含文件顺序、关键实现要点和验证检查点
type: project
---

# A-PPO 实现计划

## 实现顺序

按依赖关系从底层到顶层逐步实现，每步完成后可独立验证。

---

## Step 1：config.py — 超参数集中管理

**目标**：定义一个 `Config` dataclass 或普通类，集中存放所有超参数。

**关键字段**：

```
# 任务与训练
N = 20              # 任务数
batch_size = 32
K = 500             # 总迭代数
lr = 1e-4
gamma = 0.99
gae_lambda = 0.95
clip_eps = 0.2
ppo_epochs = 10
log_interval = 10

# 网络结构
input_dim = 4
embed_dim = 256
hidden_dim = 256
critic_hidden = 128

# 成本权重
alpha = 0.5
beta = 0.5

# 物理参数
P_t = 2.0           # UAV 发射功率 (W)
P_local = 1.0       # 本地计算功率 (W)
d = 550e3           # 卫星距离 (m)
f_carrier = 26.5e9  # 载波频率 (Hz)
B = 100e6           # 信道带宽 (Hz)
c = 3e8             # 光速 (m/s)
N0 = 1e-20          # 噪声功率谱密度 (W/Hz)
f_mec = 10e9        # S-MEC 计算频率 (cycles/s)
f_local = 1e9       # 本地计算频率 (cycles/s)
```

**验证**：`python -c "from config import Config; print(Config())"` 无报错。

---

## Step 2：env.py — 环境模型

### 2.1 DAG 任务生成（`generate_dag`）

- 随机生成 N 个任务，每个任务 4 属性：`[S_n, C_n, pred_mask, succ_mask]`
  - `S_n`：数据大小，均匀采样 [100, 500] KB
  - `C_n`：计算量，均匀采样 [1e8, 1e9] cycles
  - 依赖边：随机生成，保证 DAG 无环（拓扑序生成法）
- 返回任务属性矩阵 `(N, 4)` 和邻接关系

### 2.2 优先级排序（`compute_priority`）

- 递归计算每个任务的 upward rank：
  ```
  priority(v) = COST(v) + max(priority(succ) for succ in successors(v))
  ```
  出口任务（无后继）：`priority(v) = COST(v)`
- 按优先级降序排列，返回线性化任务序列 `(N, 4)`

### 2.3 信道模型（`compute_rate`）

```python
L = (4 * pi * d * f / c) ** 2          # FSPL
R = B * log2(1 + P_t / (L * N0))       # Shannon 速率 (bps)
```

### 2.4 成本计算（`compute_cost`）

```python
# 卸载 (action=1)
T_trans = S_n / R
T_comp  = C_n / f_mec
T_off   = T_trans + T_comp
E_off   = P_t * T_trans
cost_off = alpha * T_off + beta * E_off

# 本地 (action=0)
T_loc   = C_n / f_local
E_loc   = P_local * T_loc
cost_loc = alpha * T_loc + beta * E_loc
```

### 2.5 环境接口

```python
class TaskOffloadEnv:
    def reset() -> state (N, 4)   # 重新生成 DAG，返回线性化状态
    def step(actions) -> (reward, next_state, done)
        # reward = -sum(COST_n for n in range(N))
        # done = True（单步 episode）
```

**验证**：
```python
env = TaskOffloadEnv(Config())
state = env.reset()
assert state.shape == (20, 4)
reward, _, done = env.step([0]*20)
assert done == True
```

---

## Step 3：model.py — 神经网络

### 3.1 AttentionActor

```
输入: (B, N, 4)
→ embed: Linear(4, 256)           → (B, N, 256)
→ encoder GRU(256, 256, 2层)      → enc_hidden: (B, N, 256)
→ decoder loop (N 步):
    attention: e_ij = v_a · tanh(W_a·s_i + U_a·h_j)
    context: c_i = sum(softmax(e) * enc_hidden)
    decoder GRU input: [embed_t, c_i] → (B, 512)
    output: Linear(256, 2) + Softmax → prob (B, 2)
    sample action, record log_prob
→ 返回 actions (B, N), log_probs (B, N)
```

**注意**：
- 注意力参数 `W_a, U_a, v_a` 用 `nn.Linear` 实现
- `evaluate(states, actions)` 方法：给定固定 actions，返回 `log_probs_new, entropy`

### 3.2 CriticMLP

```
输入: (B, N*4)  ← 展平
→ Linear(N*4, 128) → tanh
→ Linear(128, 128) → tanh
→ Linear(128, 1)
→ 输出: (B, 1)
```

**验证**：
```python
actor = AttentionActor(Config())
critic = CriticMLP(Config())
x = torch.randn(4, 20, 4)
actions, log_probs = actor(x)
assert actions.shape == (4, 20)
v = critic(x.view(4, -1))
assert v.shape == (4, 1)
```

---

## Step 4：agent.py — PPO Agent

### 4.1 ReplayBuffer

```python
class ReplayBuffer:
    fields: states, actions, log_probs_old, rewards, dones
    def store(state, action, log_prob, reward, done)
    def clear()
    def get() -> dict of tensors
```

### 4.2 GAE 计算（`compute_gae`）

```python
deltas = rewards + gamma * V(next_states) * (1 - dones) - V(states)
advantages[T-1] = deltas[T-1]
for t in reversed(range(T-1)):
    advantages[t] = deltas[t] + gamma * gae_lambda * advantages[t+1]
returns = advantages + values
```

### 4.3 PPO 更新（`update`）

```python
for epoch in range(ppo_epochs):
    log_probs_new, entropy = actor.evaluate(states, actions)
    ratio = exp(log_probs_new - log_probs_old)          # (B, N)
    ratio_mean = ratio.mean(dim=1, keepdim=True)        # 对任务维度聚合

    surr1 = ratio_mean * advantages
    surr2 = clip(ratio_mean, 1-eps, 1+eps) * advantages
    actor_loss = -min(surr1, surr2).mean()

    values = critic(states.view(B, -1))
    critic_loss = 0.5 * MSE(values, returns)

    loss = actor_loss + critic_loss
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

actor_old.load_state_dict(actor.state_dict())
```

**注意**：Actor 和 Critic 共用一个 Adam 优化器，或分别使用各自优化器均可。

---

## Step 5：baselines.py — 基线算法

三个函数均接收 `(tasks: np.ndarray (N,4), env: TaskOffloadEnv)` 返回 `(actions, total_cost)`：

```python
def greedy(tasks, env):
    # 逐任务比较 cost_local vs cost_offload，选小的
    actions = [argmin([cost_loc(n), cost_off(n)]) for n in range(N)]
    return actions, env.compute_total_cost(actions)

def heft(tasks, env):
    # 按优先级降序，高优先级任务卸载(1)，其余本地(0)
    # 简化：前 N//2 高优先级任务卸载
    priority_order = argsort(priorities)[::-1]
    actions = [0] * N
    for i in priority_order[:N//2]:
        actions[i] = 1
    return actions, env.compute_total_cost(actions)

def round_robin(tasks, env):
    # 偶数索引卸载，奇数索引本地
    actions = [n % 2 for n in range(N)]
    return actions, env.compute_total_cost(actions)
```

---

## Step 6：train.py — 训练主循环

```python
cfg = Config()
env = TaskOffloadEnv(cfg)
agent = APPOAgent(cfg)
buffer = ReplayBuffer()

reward_history = []

for iteration in range(cfg.K):
    state = env.reset()                                    # (N, 4)
    state_tensor = torch.FloatTensor(state).unsqueeze(0)  # (1, N, 4)

    with torch.no_grad():
        actions, log_probs = agent.actor_old(state_tensor)

    reward, next_state, done = env.step(actions[0].numpy())
    buffer.store(state_tensor, actions, log_probs, reward, done)

    # 每 batch_size 步更新一次（或每步更新，视实现而定）
    agent.update(buffer)
    buffer.clear()

    reward_history.append(reward)

    if iteration % cfg.log_interval == 0:
        avg = np.mean(reward_history[-cfg.log_interval:])
        print(f"Iter {iteration:4d} | Reward: {avg:.4f}")

# 基线对比
print("\n=== 基线对比 ===")
state = env.reset()
tasks = state
for name, fn in [("Greedy", greedy), ("HEFT", heft), ("RoundRobin", round_robin)]:
    _, cost = fn(tasks, env)
    print(f"{name}: cost = {cost:.4f}")

appo_actions, _ = agent.actor(torch.FloatTensor(state).unsqueeze(0))
_, appo_cost = env.step(appo_actions[0].numpy())
print(f"A-PPO:      cost = {-appo_cost:.4f}")
```

---

## 验证检查点汇总

| 步骤 | 检查项 | 预期结果 |
|------|--------|----------|
| Step 1 | `Config()` 实例化 | 无报错，字段可访问 |
| Step 2 | `env.reset()` 形状 | `(20, 4)` |
| Step 2 | `env.step([0]*20)` | 返回负数 reward，done=True |
| Step 3 | Actor 前向 | `actions.shape == (B, N)` |
| Step 3 | Critic 前向 | `v.shape == (B, 1)` |
| Step 4 | `agent.update()` | loss 可反向传播，无 NaN |
| Step 5 | 三个基线运行 | 返回合理成本值 |
| Step 6 | 500 轮训练 | reward 在约 25 步内出现收敛趋势 |
| Step 6 | 最终对比 | A-PPO 成本 < Greedy, HEFT, RoundRobin |

---

## 潜在风险与注意事项

1. **数值稳定性**：FSPL 路径损耗极大（~10^20），`P_t / (L * N0)` 的 SNR 需确认量级合理，避免 log2 输入为负或极小值。建议先打印 `R` 的数值范围。

2. **动作维度聚合**：PPO ratio 是 `(B, N)` 形状，advantage 是 `(B, 1)`，需明确聚合方式（对 N 维取均值或求和）。

3. **单步 episode**：每个 episode 只有一步（reset → step → done），GAE 退化为 `advantage = reward - V(state)`，实现时注意 `dones=True` 的处理。

4. **actor_old 同步时机**：每次 `update()` 结束后同步，不要在内层 epoch 循环中同步。

5. **S_n 单位**：设计文档中 `S_n` 单位为 KB，传输时延计算时需转换为 bits（`S_n * 1024 * 8`）。
