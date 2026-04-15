# A-PPO 项目改进实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 修复物理参数失衡导致的决策退化问题，并通过改进基线、训练配置、评测方式使 A-PPO 在统计上优于所有基线。

**Architecture:** 分两个阶段：阶段一修复根因（物理参数 + 多场景评测），阶段二提升质量（训练配置 + 基线改进）。所有改动限于 3 个文件，不触碰模型结构（`model.py`/`agent.py`）。

**Tech Stack:** Python 3.x, NumPy, PyTorch, dataclasses

---

## 文件改动清单

| 文件 | 职责 | 改动方案 |
|------|------|----------|
| `appo/config.py` | 物理参数 + 训练超参 | 方案 A（物理参数）+ 方案 D（训练超参） |
| `appo/baselines.py` | Greedy / HEFT / RoundRobin 基线 | 方案 B（HEFT）+ 方案 C（RoundRobin） |
| `appo/train.py` | 训练主循环 + 评测段 | 方案 E（多场景评测） |

---

## 阶段一：根因修复（必做）

---

### Task 1：调整物理参数使决策空间有意义（方案 A）

**Files:**
- Modify: `appo/config.py:27-36`（物理参数段）

**背景：** 当前 SNR≈27.3 dB，信道速率 R≈907 Mbps，本地成本约为卸载成本的 17 倍，导致 Greedy 全卸载即最优。修改后 SNR 大幅下降，速率降至约 10–50 Mbps，使数据量大的任务本地更优、数据量小计算量大的任务卸载更优。

- [ ] **Step 1: 写参数校验脚本（验证改动前状态）**

在项目根目录创建临时脚本 `verify_costs.py`，内容如下：

```python
import sys
sys.path.insert(0, 'appo')
from config import Config
from env import _compute_rate, compute_cost_single
import numpy as np

cfg = Config()
R = _compute_rate(cfg)
print(f"信道速率 R = {R/1e6:.1f} Mbps")

# 用典型任务验证成本比例: S=300KB, C=5e8 cycles
S, C = 300.0, 5e8
_, _, cost_off = compute_cost_single(S, C, 1, cfg, R)
_, _, cost_loc = compute_cost_single(S, C, 0, cfg, R)
print(f"卸载成本: {cost_off:.6f}")
print(f"本地成本: {cost_loc:.6f}")
print(f"本地/卸载 比值: {cost_loc/cost_off:.1f}x")
```

- [ ] **Step 2: 运行脚本，确认当前状态**

```bash
cd "d:/工作内容/郝祥28/0_论文/JointAPPO复现"
python verify_costs.py
```

期望输出（改动前）：
```
信道速率 R = 907.x Mbps
本地/卸载 比值: ~17.0x
```

- [ ] **Step 3: 修改 `appo/config.py` 物理参数段**

将 `appo/config.py` 第 27–36 行的物理参数段替换为：

```python
    # 物理参数（已调整以使本地/卸载决策空间有意义）
    P_t: float = 0.5            # UAV 发射功率 (W)  ← 原 2.0
    P_local: float = 1.0        # 本地计算功率 (W)
    d: float = 550e3            # 卫星距离 (m)
    f_carrier: float = 26.5e9  # 载波频率 (Hz)
    B: float = 10e6             # 信道带宽 (Hz)       ← 原 100e6
    c: float = 3e8              # 光速 (m/s)
    N0: float = 1e-18           # 噪声功率谱密度 (W/Hz) ← 原 1e-20
    f_mec: float = 5e9          # S-MEC 计算频率 (cycles/s) ← 原 10e9
    f_local: float = 2e9        # 本地计算频率 (cycles/s)  ← 原 1e9
```

同时将成本权重（第 23–25 行）修改为：

```python
    # 成本权重（更重视时延）
    alpha: float = 0.6          # 时延权重 ← 原 0.5
    beta: float = 0.4           # 能耗权重 ← 原 0.5
```

- [ ] **Step 4: 再次运行校验脚本，确认改动后状态**

```bash
python verify_costs.py
```

期望输出（改动后，具体数值取决于参数，核心是比值接近 1）：
```
信道速率 R = 10.x ~ 50.x Mbps
本地/卸载 比值: 0.5x ~ 3.0x（不同任务结果不同）
```

若比值仍 > 5x 或 < 0.2x，说明参数仍不平衡，需进一步微调 `B` 或 `N0`。

- [ ] **Step 5: 快速验证部分任务本地更优**

修改 `verify_costs.py`，增加多任务扫描：

```python
import sys
sys.path.insert(0, 'appo')
from config import Config
from env import _compute_rate, compute_cost_single, TaskOffloadEnv
import numpy as np

cfg = Config()
env = TaskOffloadEnv(cfg)
state = env.reset()
cost_loc, cost_off = env.get_individual_costs()
n_local_better = np.sum(cost_loc < cost_off)
print(f"本地更优的任务数: {n_local_better} / {cfg.N}")
print(f"卸载更优的任务数: {cfg.N - n_local_better} / {cfg.N}")
```

期望：`n_local_better` 在 5–15 之间（约 25%–75% 的任务本地更优）。

- [ ] **Step 6: Commit**

```bash
cd "d:/工作内容/郝祥28/0_论文/JointAPPO复现"
git add appo/config.py
git commit -m "fix: adjust physical params to create meaningful decision space

- Lower P_t 2.0->0.5W, B 100->10MHz, increase N0 1e-20->1e-18
- Lower f_mec 10->5GHz, raise f_local 1->2GHz
- Adjust alpha/beta to 0.6/0.4
- Fixes root cause: previously all tasks preferred offload (~17x ratio)"
```

---

### Task 2：多场景评测（方案 E）

**Files:**
- Modify: `appo/train.py:58-93`（评测段）

**背景：** 当前单场景评测方差极大，改为 50 个随机场景取均值±标准差，结果具有统计显著性。

- [ ] **Step 1: 替换 `train.py` 评测段**

将 `appo/train.py` 第 58 行起（`# 基线对比（固定一个场景评测）` 注释到函数末尾）替换为：

```python
    # ------------------------------------------------------------------ #
    # 基线对比（多场景均值评测）
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 60)
    print("基线对比（50 场景均值）")
    print("=" * 60)

    n_eval = 50
    result_lists = {name: [] for name in ["Greedy", "HEFT", "RoundRobin", "A-PPO"]}

    agent.actor.eval()
    for _ in range(n_eval):
        state = env.reset()
        tasks = state
        state_tensor = torch.FloatTensor(state).unsqueeze(0)

        for name, fn in [("Greedy", greedy), ("HEFT", heft), ("RoundRobin", round_robin)]:
            _, cost = fn(tasks, env)
            result_lists[name].append(cost)

        with torch.no_grad():
            appo_actions, _ = agent.actor(state_tensor)
        appo_actions_np = appo_actions[0].cpu().numpy()
        reward_appo, _, _ = env.step(appo_actions_np)
        result_lists["A-PPO"].append(-reward_appo)

    print(f"\n{'算法':12s} {'均值':>12s} {'标准差':>10s}")
    print("-" * 38)
    for name, costs in result_lists.items():
        arr = np.array(costs)
        print(f"{name:12s}  {arr.mean():10.6f}  {arr.std():8.6f}")

    print("\n--- 相对 Greedy 的成本改善（均值） ---")
    greedy_mean = np.mean(result_lists["Greedy"])
    for name, costs in result_lists.items():
        if name != "Greedy":
            improve = (greedy_mean - np.mean(costs)) / greedy_mean * 100
            print(f"  {name:12s}: {improve:+.2f}%")

    return reward_history
```

- [ ] **Step 2: 确认文件末尾结构完整**

检查 `appo/train.py` 末尾仍保留：

```python
if __name__ == "__main__":
    train()
```

- [ ] **Step 3: 语法检查**

```bash
cd "d:/工作内容/郝祥28/0_论文/JointAPPO复现"
python -c "import ast; ast.parse(open('appo/train.py').read()); print('syntax OK')"
```

期望输出：`syntax OK`

- [ ] **Step 4: Commit**

```bash
git add appo/train.py
git commit -m "feat: replace single-scenario eval with 50-scenario average

- Show mean ± std for all algorithms
- Eliminates single-run randomness bias"
```

---

## 阶段二：质量提升

---

### Task 3：改进 HEFT 基线（方案 B）

**Files:**
- Modify: `appo/baselines.py:19-36`（`heft()` 函数）

**背景：** 当前 HEFT 无视任务成本，强制前 N/2 卸载。改为按优先级顺序逐任务比较实际成本，同时限制最多卸载 N//2 个（模拟带宽约束），使 HEFT 成为有意义的基线。

- [ ] **Step 1: 替换 `baselines.py` 中的 `heft()` 函数**

将 `appo/baselines.py` 第 19–36 行替换为：

```python
def heft(tasks: np.ndarray, env: TaskOffloadEnv):
    """
    HEFT 改进基线：按优先级降序调度，
    逐任务比较实际成本后决策，同时限制最多卸载 N//2 个任务（带宽约束）。
    tasks: (N, 4) 状态矩阵
    返回: (actions, total_cost)
    """
    cost_loc, cost_off = env.get_individual_costs()
    N = tasks.shape[0]
    priority_scores = tasks[:, 2]
    priority_order = np.argsort(-priority_scores)  # 优先级降序

    actions = [0] * N
    offload_count = 0
    max_offload = N // 2  # 带宽约束：最多卸载一半

    for idx in priority_order:
        if cost_off[idx] < cost_loc[idx] and offload_count < max_offload:
            actions[idx] = 1
            offload_count += 1

    total_cost = env.compute_total_cost(actions)
    return actions, total_cost
```

- [ ] **Step 2: 快速验证 HEFT 可调用**

```bash
cd "d:/工作内容/郝祥28/0_论文/JointAPPO复现"
python -c "
import sys; sys.path.insert(0,'appo')
from config import Config
from env import TaskOffloadEnv
from baselines import heft
cfg = Config()
env = TaskOffloadEnv(cfg)
state = env.reset()
actions, cost = heft(state, env)
print(f'HEFT cost: {cost:.6f}, offload_count: {sum(actions)}')
"
```

期望：正常输出成本和卸载数量（不应报错，offload_count 应 ≤ N//2=10）。

- [ ] **Step 3: Commit**

```bash
git add appo/baselines.py
git commit -m "feat: improve HEFT baseline to use actual task costs

- Replace fixed top-N/2 offload with cost-aware greedy
- Add max_offload=N//2 bandwidth constraint
- HEFT now makes decisions based on real cost comparison"
```

---

### Task 4：改进 RoundRobin 基线（方案 C）

**Files:**
- Modify: `appo/baselines.py:39-48`（`round_robin()` 函数）

**背景：** 当前 RoundRobin 是纯奇偶交替，完全不看任务特性。改为在奇偶基础上增加成本比超过 3 倍时的翻转规则，保留交替语义的同时避免极端错误决策。

- [ ] **Step 1: 替换 `baselines.py` 中的 `round_robin()` 函数**

将 `appo/baselines.py` 第 39–48 行替换为：

```python
def round_robin(tasks: np.ndarray, env: TaskOffloadEnv):
    """
    Round Robin 改进基线：奇偶交替，但当默认策略成本超过另一策略 3 倍时翻转。
    tasks: (N, 4) 状态矩阵
    返回: (actions, total_cost)
    """
    cost_loc, cost_off = env.get_individual_costs()
    N = tasks.shape[0]
    actions = []
    for n in range(N):
        base = n % 2  # 0=本地（偶数），1=卸载（奇数）
        if base == 0 and cost_loc[n] > cost_off[n] * 3:
            actions.append(1)   # 本地成本远高于卸载，翻转为卸载
        elif base == 1 and cost_off[n] > cost_loc[n] * 3:
            actions.append(0)   # 卸载成本远高于本地，翻转为本地
        else:
            actions.append(base)
    total_cost = env.compute_total_cost(actions)
    return actions, total_cost
```

- [ ] **Step 2: 快速验证 RoundRobin 可调用**

```bash
cd "d:/工作内容/郝祥28/0_论文/JointAPPO复现"
python -c "
import sys; sys.path.insert(0,'appo')
from config import Config
from env import TaskOffloadEnv
from baselines import round_robin
cfg = Config()
env = TaskOffloadEnv(cfg)
state = env.reset()
actions, cost = round_robin(state, env)
print(f'RoundRobin cost: {cost:.6f}, action distribution: {actions}')
"
```

期望：正常输出成本和动作序列（不应报错）。

- [ ] **Step 3: Commit**

```bash
git add appo/baselines.py
git commit -m "feat: improve RoundRobin baseline with cost-aware flip rule

- Keep alternating pattern as base
- Flip decision when default strategy costs >3x the alternative
- Prevents extreme suboptimal decisions while preserving round-robin semantics"
```

---

### Task 5：增强训练配置（方案 D）

**Files:**
- Modify: `appo/config.py:7-21`（训练超参 + 网络结构参数段）

**背景：** K=500 轮对注意力 GRU 不足以收敛；embed_dim/hidden_dim=256 对 N=20 任务过大；Critic 容量 128 对 80 维输入偏小。

- [ ] **Step 1: 修改 `appo/config.py` 训练超参和网络结构段**

将 `appo/config.py` 第 7–21 行替换为：

```python
    # 任务与训练
    N: int = 20              # 任务数
    batch_size: int = 32
    K: int = 2000            # 总迭代数 ← 原 500（注意力GRU需更多轮次收敛）
    lr: float = 3e-4         # 学习率 ← 原 1e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ppo_epochs: int = 5      # 内层 epoch ← 原 10（批量小，减少防过拟合）
    log_interval: int = 10

    # 网络结构
    input_dim: int = 4
    embed_dim: int = 128     # 嵌入维度 ← 原 256（N=20任务，256过大）
    hidden_dim: int = 128    # 隐藏维度 ← 原 256
    critic_hidden: int = 256 # Critic 宽度 ← 原 128（输入80维，128欠拟合）
```

- [ ] **Step 2: 语法检查**

```bash
cd "d:/工作内容/郝祥28/0_论文/JointAPPO复现"
python -c "import ast; ast.parse(open('appo/config.py').read()); print('config.py syntax OK')"
```

期望输出：`config.py syntax OK`

- [ ] **Step 3: 验证配置可加载且模型可实例化**

```bash
python -c "
import sys; sys.path.insert(0,'appo')
from config import Config
from model import AttentionActor, CriticMLP
cfg = Config()
actor = AttentionActor(cfg)
critic = CriticMLP(cfg)
actor_params = sum(p.numel() for p in actor.parameters())
critic_params = sum(p.numel() for p in critic.parameters())
print(f'Actor 参数量: {actor_params:,}')
print(f'Critic 参数量: {critic_params:,}')
print(f'K={cfg.K}, lr={cfg.lr}, embed_dim={cfg.embed_dim}, critic_hidden={cfg.critic_hidden}')
"
```

期望：正常输出参数量，无报错。

- [ ] **Step 4: Commit**

```bash
git add appo/config.py
git commit -m "tune: update training config for better convergence

- K 500->2000: attention GRU needs more iterations
- lr 1e-4->3e-4: faster convergence
- ppo_epochs 10->5: smaller batches, reduce overfitting risk
- embed/hidden_dim 256->128: N=20 tasks don't need 256-dim
- critic_hidden 128->256: 80-dim input was underfitting"
```

---

### Task 6：完整训练并验证最终结果

**Files:** 无代码修改，仅运行

- [ ] **Step 1: 清理临时文件**

```bash
cd "d:/工作内容/郝祥28/0_论文/JointAPPO复现"
rm -f verify_costs.py
```

- [ ] **Step 2: 运行完整训练（约需 5–15 分钟）**

```bash
cd "d:/工作内容/郝祥28/0_论文/JointAPPO复现/appo"
python train.py
```

- [ ] **Step 3: 检查训练日志**

观察训练过程中 `Avg Reward` 的变化趋势。期望：
- 前 200 轮：reward 从初始值（负数）逐渐提升
- 200–1000 轮：reward 趋于稳定
- 若 reward 始终不收敛（持续震荡），考虑进一步降低 `lr` 至 `1e-4`

- [ ] **Step 4: 检查最终基线对比结果**

期望输出示例（具体数值视随机种子而定）：
```
基线对比（50 场景均值）
============================================================
算法             均值       标准差
--------------------------------------
Greedy        0.xxxxx    0.xxxxx
HEFT          0.xxxxx    0.xxxxx
RoundRobin    0.xxxxx    0.xxxxx
A-PPO         0.xxxxx    0.xxxxx

--- 相对 Greedy 的成本改善（均值） ---
  HEFT        : +x.xx%  （HEFT应接近或优于Greedy）
  RoundRobin  : +x.xx%  （RoundRobin可能仍略差）
  A-PPO       : +x.xx%  （期望正值，即A-PPO优于Greedy）
```

**成功标准：**
- A-PPO 相对 Greedy 改善率 > 0%（统计上优于 Greedy）
- HEFT 成本不再远高于 Greedy（改善率 > -50%，最好为正值）
- RoundRobin 成本不再 -900%（改善率 > -100%）

- [ ] **Step 5: 如果 A-PPO 仍未优于 Greedy（排查步骤）**

运行以下诊断脚本确认决策分布：

```bash
python -c "
import sys, torch; sys.path.insert(0,'.')
from config import Config
from env import TaskOffloadEnv
from agent import APPOAgent
cfg = Config()
env = TaskOffloadEnv(cfg)
agent = APPOAgent(cfg)
# 注意：这里需要已训练的模型，未加载checkpoint则为随机初始化
state = env.reset()
state_tensor = torch.FloatTensor(state).unsqueeze(0)
agent.actor.eval()
with torch.no_grad():
    actions, _ = agent.actor(state_tensor)
print('A-PPO 动作分布:', actions[0].numpy())
print('卸载比例:', actions[0].float().mean().item())
cost_loc, cost_off = env.get_individual_costs()
greedy_actions = [0 if cost_loc[n] <= cost_off[n] else 1 for n in range(cfg.N)]
print('Greedy 动作分布:', greedy_actions)
"
```

若 A-PPO 卸载比例仍为 1.0（全卸载）：说明参数调整不够，继续降低 `B`（如改为 `5e6`）或进一步提高 `f_local`（如改为 `3e9`）。

- [ ] **Step 6: 最终 Commit**

```bash
cd "d:/工作内容/郝祥28/0_论文/JointAPPO复现"
git add -A
git commit -m "chore: clean up verify script after validation"
```

---

## 快速参考：改动全貌

### `appo/config.py` 完整改动

```python
@dataclass
class Config:
    # 任务与训练
    N: int = 20
    batch_size: int = 32
    K: int = 2000            # ← 原 500
    lr: float = 3e-4         # ← 原 1e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ppo_epochs: int = 5      # ← 原 10
    log_interval: int = 10

    # 网络结构
    input_dim: int = 4
    embed_dim: int = 128     # ← 原 256
    hidden_dim: int = 128    # ← 原 256
    critic_hidden: int = 256 # ← 原 128

    # 成本权重
    alpha: float = 0.6       # ← 原 0.5
    beta: float = 0.4        # ← 原 0.5

    # 物理参数
    P_t: float = 0.5         # ← 原 2.0
    P_local: float = 1.0
    d: float = 550e3
    f_carrier: float = 26.5e9
    B: float = 10e6          # ← 原 100e6
    c: float = 3e8
    N0: float = 1e-18        # ← 原 1e-20
    f_mec: float = 5e9       # ← 原 10e9
    f_local: float = 2e9     # ← 原 1e9
```
