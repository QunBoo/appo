from dataclasses import dataclass


@dataclass
class Config:
    # 任务与训练
    N: int = 20              # 任务数
    batch_size: int = 32
    K: int = 2000            # 总迭代数 ← 原 500（注意力GRU需更多轮次收敛）
    lr: float = 3e-4         # ← 原 1e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ppo_epochs: int = 5      # ← 原 10（批量小，减少防过拟合）
    log_interval: int = 10

    # 网络结构
    input_dim: int = 4
    embed_dim: int = 128     # ← 原 256（N=20任务，256过大）
    hidden_dim: int = 128    # ← 原 256
    critic_hidden: int = 256 # ← 原 128（输入80维，128欠拟合）

    # 成本权重（更重视时延）
    alpha: float = 0.6          # 时延权重 ← 原 0.5
    beta: float = 0.4           # 能耗权重 ← 原 0.5

    # 物理参数（已调整以使本地/卸载决策空间有意义）
    P_t: float = 0.5            # UAV 发射功率 (W)  ← 原 2.0
    P_local: float = 1.0        # 本地计算功率 (W)
    d: float = 550e3            # 卫星距离 (m)
    f_carrier: float = 26.5e9   # 载波频率 (Hz)
    B: float = 1e7              # 信道带宽 (Hz)       ← 原 1e8
    c: float = 3e8              # 光速 (m/s)
    N0: float = 1e-18           # 噪声功率谱密度 (W/Hz) ← 原 1e-20
    f_mec: float = 5e9          # S-MEC 计算频率 (cycles/s) ← 原 10e9
    f_local: float = 2e9        # 本地计算频率 (cycles/s)  ← 原 1e9
