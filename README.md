# A-PPO: 卫星边缘计算任务卸载算法

基于深度强化学习的 UAV-LEO 卫星边缘计算任务卸载优化算法复现。

## 项目概述

本项目实现 A-PPO（Attention-based PPO）协作算法，通过深度强化学习优化由无人机（UAV）收集并卸载至近地轨道（LEO）卫星边缘服务器（S-MEC）的任务处理方案，以最小化系统总成本（时延与能耗）。

### 核心特性

- **注意力 GRU 网络**：基于 Seq2Seq 注意力机制处理 DAG 任务依赖关系
- **PPO 强化学习**：使用截断代理目标的策略优化算法
- **GAE 优势估计**：广义优势估计提升学习稳定性
- **基线对比**：内置 Greedy、HEFT、Round Robin 基线算法

## 项目结构

```
appo/
├── config.py       # 超参数集中管理
├── env.py          # 环境：DAG生成、信道模型、成本计算
├── model.py         # Actor（注意力GRU）+ Critic（MLP）
├── agent.py         # APPOAgent：GAE、PPO更新、经验缓冲区
├── baselines.py     # Greedy、HEFT、Round Robin 基线算法
└── train.py         # 训练主循环
```

## 环境要求

- Python 3.7+
- PyTorch 1.0+

## 安装

```bash
pip install -r requirements.txt
```

## 快速开始

```bash
cd appo
python train.py
```

## 算法原理

### 问题建模

将应用建模为有向无环图 $G = <V, E>$，每个任务节点包含：
- $S_n$：数据大小（KB）
- $C_n$：计算量（cycles）
- $pred_n$：前驱任务集合
- $succ_n$：后继任务集合

### 决策变量

$\Lambda_n \in \{0, 1\}$：
- 0：本地处理
- 1：卸载至 S-MEC

### 成本函数

**卸载方案：**
$$T_n^{off} = \frac{S_n}{R_n} + \frac{C_n}{f_{MEC}}$$
$$E_n^{off} = P_t \cdot \frac{S_n}{R_n}$$

**本地方案：**
$$T_n^{loc} = \frac{C_n}{f_{local}}$$
$$E_n^{loc} = P_{local} \cdot T_n^{loc}$$

**综合成本：**
$$COST_n = \alpha \cdot T_n + \beta \cdot E_n$$

### 网络架构

**Actor（注意力 GRU）：**
```
输入: (B, N, 4)
→ Linear(4, 256)
→ GRU Encoder (2层, 256隐单元)
→ 解码循环 N 步:
    - 注意力: e_ij = v_a · tanh(W_a·s_i + U_a·h_j)
    - 上下文: c_i = Σ a_ij · h_j
    - GRU Decoder 输入: [embed_t, c_i]
→ Linear(256, 2) + Softmax → 动作概率
```

**Critic（MLP）：**
```
输入: (B, N*4) 展平
→ Linear(N*4, 128) → tanh
→ Linear(128, 128) → tanh
→ Linear(128, 1) → 状态价值
```

## 超参数配置

| 参数 | 默认值 | 描述 |
|------|--------|------|
| N | 20 | 任务数 |
| K | 500 | 总迭代数 |
| batch_size | 32 | 批大小 |
| lr | 1e-4 | 学习率 |
| gamma | 0.99 | 折扣因子 |
| gae_lambda | 0.95 | GAE 参数 |
| clip_eps | 0.2 | PPO 截断范围 |
| ppo_epochs | 10 | 内层循环次数 |

## 验证指标

- **收敛性**：算法应在约 25 个 Step 内表现出收敛趋势
- **成本降低**：在 N=20 的任务规模下，A-PPO 总成本应优于 Greedy、HEFT 和 Round Robin

## 参考论文

[Joint Multi-Task Offloading and Resource Allocation for Mobile Edge Computing Systems in Satellite IoT]
