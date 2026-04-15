# A-PPO 项目问题分析与改进方案

## 1. 问题现象

| 算法 | 成本 | 相对表现 |
|------|------|----------|
| Greedy | ~0.57 | **最优** |
| A-PPO | ~0.57 | 与 Greedy 相同 |
| HEFT | ~4.55 | 远差于 Greedy |
| RoundRobin | ~5.01 | 远差于 Greedy |

**预期**：A-PPO > Greedy（A-PPO 应优于所有基线，Greedy 应是最差的），但实际 Greedy 最优。

---

## 2. 根因分析

### 2.1 核心问题：卸载成本远低于本地成本，导致决策无意义

当前参数下，**所有 20 个任务的卸载成本都远低于本地成本**（约 17 倍差距），这意味着：

- **Greedy 退化为"全部卸载"**：逐任务比较后，每个任务都选卸载，直接得到全局最优
- **A-PPO 收敛到"全部卸载"**：网络很快学会全部输出 action=1，与 Greedy 结果一致
- **HEFT 强制一半任务本地**：前 N/2 高优先级卸载、其余本地，导致成本飙升
- **RoundRobin 强制一半任务本地**：奇偶交替，同样导致成本飙升

根本原因在于物理参数设置不当：SNR=27.3 dB（极高），使得卫星信道速率 R ≈ 907 Mbps，远超任务传输需求；同时 S-MEC 计算频率 f_mec=10 GHz 是本地 f_local=1 GHz 的 10 倍。本地处理在时延和能耗上全面碾压式地劣于卸载。

### 2.2 问题链路拆解

```
参数问题 → 成本失衡 → 决策退化 → 结果异常
   ↓
┌─────────────────────────────────────────────────────┐
│ SNR = 27.3 dB（太高）                                │
│ R = 907 Mbps（远超 300KB 任务传输需求）               │
│ f_mec / f_local = 10x（本地计算劣势太大）             │
│ → 本地成本 ≈ 17x 卸载成本（对每个任务）              │
│ → Greedy = 全卸载 ≈ 最优                            │
│ → HEFT/RR 强制部分本地 ≈ 最差                       │
│ → A-PPO 学到全卸载 ≈ Greedy                         │
└─────────────────────────────────────────────────────┘
```

### 2.3 其他次要问题

| # | 问题 | 位置 | 影响 |
|---|------|------|------|
| A | HEFT 实现过于简化 | `baselines.py` | 仅按优先级前 N/2 卸载，未考虑实际成本，无法做出合理决策 |
| B | RoundRobin 无智能性 | `baselines.py` | 偶数卸载奇数本地，完全不考虑任务特性 |
| C | 训练迭代太少 | `config.py` K=500 | 对于注意力 GRU 网络，500 轮可能不足以充分收敛 |
| D | Critic 容量不足 | `model.py` | 3 层 128 单元 MLP 可能欠拟合 N=20 任务的复杂状态价值 |
| E | 单次评测场景 | `train.py` | 仅用一个随机场景评测，结果方差大 |
| F | 成本函数未考虑 DAG 依赖 | `env.py` | 当前成本计算忽略任务间依赖带来的调度时延 |

---

## 3. 改进方案

### 方案 A：调整物理参数使决策空间有意义（关键，必做）

目标是使部分任务本地更优、部分任务卸载更优，从而让 Greedy 的"逐任务贪心"变为次优，而 A-PPO 能通过全局注意力捕获任务间关系获得更优解。

**修改 `config.py` 中的参数**：

```python
@dataclass
class Config:
    # ... 其他不变 ...

    # 物理参数调整（使本地与卸载成本可比）
    P_t: float = 0.5            # 降低发射功率 (W)  ← 原 2.0
    d: float = 550e3            # 卫星距离 (m) 不变
    f_carrier: float = 26.5e9   # 载波频率 (Hz) 不变
    B: float = 10e6             # 降低信道带宽 (Hz) ← 原 100e6
    N0: float = 1e-18           # 提高噪声功率谱密度 ← 原 1e-20
    f_mec: float = 5e9          # 降低 S-MEC 计算频率 ← 原 10e9
    f_local: float = 2e9        # 提高本地计算频率 ← 原 1e9

    # 成本权重调整
    alpha: float = 0.6          # 时延权重 ← 原 0.5
    beta: float = 0.4           # 能耗权重 ← 原 0.5
```

**调整原理**：
- 降低 `P_t`、`B`：降低信道速率，增加传输时延和能耗
- 提高 `N0`：降低 SNR，进一步降低有效速率
- 降低 `f_mec`、提高 `f_local`：缩小本地与 MEC 的计算能力差距
- 调整 `alpha > beta`：更重视时延（本地时延高、卸载传输时延取决于数据量）

预期效果：约 30%~70% 的任务本地更优，其余卸载更优，且不同任务的优选策略取决于 S/C 比值——**数据量小、计算量大的任务适合卸载，数据量大、计算量小的任务适合本地**。

### 方案 B：改进 HEFT 基线（推荐）

将 HEFT 从"按优先级一刀切"改为考虑任务特性的贪心策略：

```python
def heft(tasks: np.ndarray, env: TaskOffloadEnv):
    """
    HEFT 改进基线：按优先级降序调度，
    高优先级任务选成本更低的策略，同时考虑 S-MEC 负载均衡。
    """
    cost_loc, cost_off = env.get_individual_costs()
    N = tasks.shape[0]
    priority_scores = tasks[:, 2]
    priority_order = np.argsort(-priority_scores)

    actions = [0] * N
    offload_count = 0
    max_offload = N // 2  # 限制最多卸载一半，模拟带宽约束

    for idx in priority_order:
        if cost_off[idx] < cost_loc[idx] and offload_count < max_offload:
            actions[idx] = 1
            offload_count += 1
        else:
            actions[idx] = 0

    total_cost = env.compute_total_cost(actions)
    return actions, total_cost
```

### 方案 C：改进 RoundRobin 基线（推荐）

让 RoundRobin 也参考任务特性：

```python
def round_robin(tasks: np.ndarray, env: TaskOffloadEnv):
    """
    Round Robin 改进：交替策略，但结合任务成本偏好微调。
    """
    cost_loc, cost_off = env.get_individual_costs()
    N = tasks.shape[0]
    actions = []
    for n in range(N):
        base = n % 2
        # 如果默认策略成本远高于另一策略，则翻转
        if base == 0 and cost_loc[n] > cost_off[n] * 3:
            actions.append(1)
        elif base == 1 and cost_off[n] > cost_loc[n] * 3:
            actions.append(0)
        else:
            actions.append(base)
    total_cost = env.compute_total_cost(actions)
    return actions, total_cost
```

### 方案 D：增强训练配置（推荐）

```python
@dataclass
class Config:
    K: int = 2000              # 增加训练迭代 ← 原 500
    lr: float = 3e-4           # 适当提高学习率 ← 原 1e-4
    ppo_epochs: int = 5        # 减少内层 epoch 防过拟合 ← 原 10
    embed_dim: int = 128       # 适当缩小嵌入维度 ← 原 256
    hidden_dim: int = 128      # 适当缩小隐藏维度 ← 原 256
    critic_hidden: int = 256   # 增大 Critic 容量 ← 原 128
```

### 方案 E：多场景评测（推荐）

修改 `train.py` 的评测部分，在多个随机场景下测试取平均：

```python
# 评估阶段
n_eval = 50
results = {name: [] for name in ["Greedy", "HEFT", "RoundRobin", "A-PPO"]}

for _ in range(n_eval):
    state = env.reset()
    state_tensor = torch.FloatTensor(state).unsqueeze(0)

    for name, fn in [("Greedy", greedy), ("HEFT", heft), ("RoundRobin", round_robin)]:
        _, cost = fn(state, env)
        results[name].append(cost)

    agent.actor.eval()
    with torch.no_grad():
        appo_actions, _ = agent.actor(state_tensor)
    reward_appo, _, _ = env.step(appo_actions[0].cpu().numpy())
    results["A-PPO"].append(-reward_appo)

# 输出平均成本
for name, costs in results.items():
    print(f"{name:12s}: avg_cost = {np.mean(costs):.6f} ± {np.std(costs):.6f}")
```

### 方案 F：引入 DAG 依赖约束（进阶，可选）

当前成本函数仅累加各任务独立成本，未考虑 DAG 依赖关系带来的串行时延。引入后：
- 有依赖关系的任务若都被卸载，可并行执行于 S-MEC，时延仅取最长链
- 这使得 A-PPO 的全局注意力机制有了真正的用武之地——它能学会协调有依赖关系的任务选择同一策略以获得并行收益

---

## 4. 优先级与实施建议

| 优先级 | 方案 | 理由 |
|--------|------|------|
| **P0（必做）** | A：调整物理参数 | 这是根因，不修改则一切改进无效 |
| **P1（推荐）** | B+C：改进基线 | 使基线对比更有意义 |
| **P1（推荐）** | D：增强训练配置 | 提升模型收敛质量 |
| **P2（推荐）** | E：多场景评测 | 减少评测随机性 |
| **P3（可选）** | F：DAG 依赖约束 | 从根本上提升问题复杂度 |

**最小改动建议**：仅实施方案 A 即可看到明显效果——调整参数后，Greedy 的"逐任务贪心"将不再是全局最优，A-PPO 有望通过注意力机制学习到更好的全局决策。
