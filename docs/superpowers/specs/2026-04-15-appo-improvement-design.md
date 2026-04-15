# A-PPO 项目改进设计文档

**日期**: 2026-04-15  
**状态**: 已批准  
**问题根因**: 物理参数设置导致决策空间退化，全卸载恒为最优，A-PPO 无法体现优势

---

## 1. 问题背景

训练结束后基线对比结果异常：

| 算法 | 成本 | 相对 Greedy |
|------|------|-------------|
| Greedy | 0.6898 | — |
| A-PPO | 0.6898 | +0.00% |
| HEFT | 5.2593 | -662% |
| RoundRobin | 7.0378 | -920% |

**根因**：`config.py` 中 SNR=27.3 dB（极高），信道速率 R≈907 Mbps，本地计算频率 1 GHz vs MEC 10 GHz，导致所有任务卸载成本恒低于本地成本约 17 倍。Greedy 逐任务贪心等价于全局最优（全卸载），A-PPO 也收敛到全卸载，二者完全相同。

---

## 2. 改进设计

### 阶段一：阻塞性修复（必做）

#### 方案 A：调整物理参数（`config.py`）

目标：使约 30%–70% 的任务本地更优，决策空间有意义。

| 参数 | 当前值 | 改为 | 原理 |
|------|--------|------|------|
| `P_t` | 2.0 W | 0.5 W | 降低发射功率，增加传输能耗 |
| `B` | 100e6 Hz | 10e6 Hz | 降低带宽，降低信道速率 |
| `N0` | 1e-20 W/Hz | 1e-18 W/Hz | 提高噪声，进一步降低 SNR |
| `f_mec` | 10e9 cycles/s | 5e9 cycles/s | 缩小 MEC 计算优势 |
| `f_local` | 1e9 cycles/s | 2e9 cycles/s | 提高本地计算能力 |
| `alpha` | 0.5 | 0.6 | 更重视时延（本地时延高） |
| `beta` | 0.5 | 0.4 | 相应调整能耗权重 |

预期效果：信道速率降至约 10–50 Mbps，数据量大的任务（S_n 高）本地更优，数据量小计算量大的任务（C_n 高）卸载更优。

#### 方案 E：多场景评测（`train.py`）

将评测段从单场景改为 50 个随机场景取均值±标准差。

**改动范围**：`train.py` 第 58–91 行（评测段全部重写）

核心逻辑：
```python
n_eval = 50
results = {name: [] for name in ["Greedy", "HEFT", "RoundRobin", "A-PPO"]}
for _ in range(n_eval):
    state = env.reset()
    # 各基线和 A-PPO 都在同一场景上评测
    ...
# 输出均值±标准差
```

---

### 阶段二：质量提升（推荐）

#### 方案 B：改进 HEFT 基线（`baselines.py`，`heft()` 函数）

将"按优先级前 N/2 强制卸载"改为"按优先级顺序，逐任务比较实际成本后决策，并限制最多卸载 N//2 个任务（带宽约束）"。

```python
def heft(tasks, env):
    cost_loc, cost_off = env.get_individual_costs()
    priority_order = np.argsort(-tasks[:, 2])  # 优先级降序
    actions = [0] * N
    offload_count = 0
    for idx in priority_order:
        if cost_off[idx] < cost_loc[idx] and offload_count < N // 2:
            actions[idx] = 1
            offload_count += 1
    return actions, env.compute_total_cost(actions)
```

#### 方案 C：改进 RoundRobin 基线（`baselines.py`，`round_robin()` 函数）

在奇偶交替基础上增加"成本差超过 3 倍时翻转"规则：

```python
def round_robin(tasks, env):
    cost_loc, cost_off = env.get_individual_costs()
    actions = []
    for n in range(N):
        base = n % 2
        if base == 0 and cost_loc[n] > cost_off[n] * 3:
            actions.append(1)
        elif base == 1 and cost_off[n] > cost_loc[n] * 3:
            actions.append(0)
        else:
            actions.append(base)
    return actions, env.compute_total_cost(actions)
```

#### 方案 D：增强训练配置（`config.py`）

| 参数 | 当前值 | 改为 | 原理 |
|------|--------|------|------|
| `K` | 500 | 2000 | 注意力GRU收敛慢，500轮不足 |
| `lr` | 1e-4 | 3e-4 | 适当加速收敛 |
| `ppo_epochs` | 10 | 5 | 批量小（32步），减少内层epoch防过拟合 |
| `embed_dim` | 256 | 128 | N=20任务，256维过大，缩小后参数量减4倍 |
| `hidden_dim` | 256 | 128 | 同上 |
| `critic_hidden` | 128 | 256 | Critic输入80维，128宽欠拟合，扩容 |

---

## 3. 文件改动清单

| 文件 | 方案 | 改动性质 |
|------|------|----------|
| `appo/config.py` | A + D | 参数修改，共 13 行 |
| `appo/baselines.py` | B + C | 函数重写，各约 15 行 |
| `appo/train.py` | E | 评测段重写，约 30 行 |

---

## 4. 实施顺序与验证

1. **先做方案 A**（`config.py` 物理参数）→ 验证 `get_individual_costs()` 输出，确认部分任务本地更优
2. **同时做方案 E**（`train.py` 多场景评测）→ 独立改动，无依赖
3. **运行训练**，观察基线对比是否改善
4. **再做方案 D**（`config.py` 训练超参）→ 重新训练，观察收敛曲线
5. **再做方案 B+C**（`baselines.py`）→ 再次对比，观察 HEFT/RR 是否合理

---

## 5. 成功标准

- Greedy 不再是最优，部分场景 A-PPO 相对 Greedy 有正向改善
- HEFT 成本在合理范围内（接近或优于 Greedy）
- A-PPO 在 50 场景均值上统计优于 Greedy（改善率 > 0）
