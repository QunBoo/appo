---
name: A-PPO 算法复现项目设计文档
description: UAV-LEO卫星边缘计算任务卸载的A-PPO强化学习算法复现，包含环境模型、注意力GRU Actor、MLP Critic、PPO更新逻辑和基线算法
type: project
---

# A-PPO 算法复现项目设计文档

## 1. 项目概述

复现 A-PPO（Attention-based PPO）协作算法，通过深度强化学习优化由无人机（UAV）收集并卸载至近地轨道（LEO）卫星边缘服务器（S-MEC）的任务处理方案，以最小化系统总成本（时延与能耗）。

**用途**：学术复现验证，跑通算法并复现收敛曲线与基线对比结果。

---

## 2. 项目结构

```
appo/
├── config.py       # 所有超参数集中管理
├── env.py          # 环境：DAG生成、信道模型、成本计算
├── model.py        # Actor（注意力GRU）+ Critic（MLP）
├── agent.py        # APPOAgent：GAE、PPO更新、经验缓冲区
├── baselines.py    # Greedy、HEFT、Round Robin
└── train.py        # 训练主循环 + 终端日志
```

---

## 3. 环境模型（env.py）

### 3.1 DAG 任务生成

随机生成 N 个任务节点，每个任务包含 4 个属性：
- $S_n$：数据大小（KB）
- $C_n$：计算量（cycles）
- $pred_n$：前驱任务集合
- $succ_n$：后继任务集合

随机生成有向无环图的依赖边，确保无环。

### 3.2 优先级排序（DAG 线性化）

递归计算每个任务的优先级：
- 出口任务：$priority(v_n) = COST_n$
- 非出口任务：$priority(v_n) = COST_n + \max_{v_i \in succ(v_n)} priority(v_i)$

按优先级降序排列，生成线性任务序列输入网络。

### 3.3 LEO 卫星信道模型

采用自由空间路径损耗（FSPL）模型：

**路径损耗：**
$$L_n = \left(\frac{4\pi d f}{c}\right)^2$$

参数：
- $d$：UAV 到卫星距离，约 550 km
- $f$：载波频率，Ka 波段 26.5 GHz
- $c$：光速 $3 \times 10^8$ m/s

**传输速率（Shannon 公式）：**
$$R_n = B \log_2\left(1 + \frac{P_t}{L_n \cdot N_0}\right)$$

参数：
- $B$：信道带宽（MHz）
- $P_t$：UAV 发射功率（W）
- $N_0$：噪声功率谱密度

### 3.4 成本计算

**卸载方案（$\Lambda_n = 1$）：**
- 传输时延：$T_n^{trans} = S_n / R_n$
- 计算时延：$T_n^{comp} = C_n / f_{MEC}$
- 总时延：$T_n^{off} = T_n^{trans} + T_n^{comp}$
- 能耗：$E_n^{off} = P_t \cdot T_n^{trans}$

**本地方案（$\Lambda_n = 0$）：**
- 时延：$T_n^{loc} = C_n / f_{local}$
- 能耗：$E_n^{loc} = P_{local} \cdot T_n^{loc}$

**综合成本：**
$$COST_n = \alpha \cdot T_n + \beta \cdot E_n$$

其中 $\alpha, \beta$ 为时延与能耗的权重系数（默认各 0.5）。

**奖励函数：**
$$R = -\sum_{n=1}^{N} COST_n$$

---

## 4. 神经网络模型（model.py）

### 4.1 Actor：注意力 GRU 网络（AttentionActor）

输入：线性化任务序列，形状 $(B, N, 4)$

**前向流程：**
1. 嵌入层：`Linear(4 → embed_dim=256)`
2. 编码器：2 层 GRU，hidden_dim=256，输出所有时间步隐状态 $\{h_j\}$
3. 解码器（逐步，共 N 步）：
   - 注意力权重：$e_{ij} = v_a \cdot \tanh(W_a \cdot s_i + U_a \cdot h_j)$
   - 归一化：$a_{ij} = \text{softmax}(e_{ij})$
   - 语义向量：$c_i = \sum_j a_{ij} h_j$
   - 拼接输入：$[embedded_t, c_i]$ → 2 层 GRU
   - 输出：`Linear(256 → 2)` + Softmax → 二进制概率分布
4. 采样动作，记录 log_prob

**返回值：** `(actions, log_probs)`，形状均为 $(B, N)$

支持 `evaluate(states, actions)` 方法，用于 PPO 更新时重新计算 log_prob 和 entropy。

### 4.2 Critic：MLP 网络

输入：展平状态向量，形状 $(B, N \times 4)$

结构：3 层全连接，每层 128 单元，tanh 激活，输出标量 $V(x_t)$

---

## 5. PPO Agent（agent.py）

### 5.1 经验缓冲区（ReplayBuffer）

存储字段：`states`、`actions`、`log_probs_old`、`rewards`、`dones`

提供 `store()` 和 `clear()` 方法，每次 iteration 结束后清空。

### 5.2 GAE 优势估计

$$\delta_t = r_t + \gamma V(x_{t+1}) - V(x_t)$$
$$\hat{A}_t = \sum_{k=0}^{T-t} (\gamma \lambda)^k \delta_{t+k}$$

returns = advantages + values，用于 Critic 的 MSE 损失目标。

### 5.3 PPO 更新逻辑

内层循环（默认 10 epochs）：
1. 用当前 Actor 重新计算 `log_probs_new` 和 entropy
2. 计算比率：$r_t(\phi) = \exp(\log\pi_{new} - \log\pi_{old})$
3. Clipped surrogate loss：
   $$L^{CLIP} = -\mathbb{E}\left[\min\left(r_t \hat{A},\ \text{clip}(r_t, 1-\epsilon, 1+\epsilon)\hat{A}\right)\right]$$
4. Critic loss：$L^{VF} = 0.5 \cdot \text{MSE}(V(x_t),\ \text{returns})$
5. 总损失：$L = L^{CLIP} + L^{VF}$，Adam 优化器更新
6. 内层循环结束后同步旧网络：`actor_old.load_state_dict(actor.state_dict())`

---

## 6. 基线算法（baselines.py）

三个基线均接收线性化任务序列，返回决策向量和对应总成本：

- **Greedy**：逐任务比较本地成本与卸载成本，选择较小的那个
- **HEFT**：基于任务优先级，优先将高优先级任务卸载到 S-MEC
- **Round Robin**：按任务顺序交替分配，奇数索引本地，偶数索引卸载

---

## 7. 训练主循环（train.py）

```
初始化 env, agent, buffer

for iteration in range(K):
    # 采样阶段：用 actor_old 生成动作
    state = env.reset()
    actions, log_probs = agent.actor_old(state)
    reward, next_state = env.step(actions)
    buffer.store(state, actions, log_probs, reward)

    # 更新阶段
    agent.update(buffer)
    buffer.clear()

    # 日志打印
    if iteration % log_interval == 0:
        print(f"Iter {iteration} | Reward: {reward:.4f} | Cost: {cost:.4f} | Loss: {loss:.4f}")

# 训练结束后运行基线对比
run_baselines(env)
print("A-PPO vs Greedy vs HEFT vs RoundRobin 成本对比")
```

---

## 8. 超参数配置（config.py）

| 参数 | 值 |
|------|-----|
| N（任务数） | 20 |
| batch_size B | 32 |
| 总迭代数 K | 500 |
| 学习率 lr | 1e-4 |
| 折扣因子 γ | 0.99 |
| GAE λ | 0.95 |
| 截断参数 ε | 0.2 |
| PPO 内层 epochs | 10 |
| embed_dim / hidden_dim | 256 |
| Critic hidden_dim | 128 |
| 成本权重 α, β | 0.5, 0.5 |
| UAV 发射功率 $P_t$ | 2 W |
| 本地计算功率 $P_{local}$ | 1 W |
| 卫星高度 d | 550 km |
| 载波频率 f | 26.5 GHz |
| 信道带宽 B | 100 MHz |
| S-MEC 计算频率 $f_{MEC}$ | 10 GHz |
| 本地计算频率 $f_{local}$ | 1 GHz |

---

## 9. 验证指标

- **收敛性**：算法应在约 25 个 Step 内表现出收敛趋势
- **成本降低**：在 N=20 的任务规模下，A-PPO 总成本应优于 Greedy、HEFT 和 Round Robin
