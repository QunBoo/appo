from dataclasses import dataclass


@dataclass
class Config:
    # 任务与训练
    N: int = 20              # 任务数
    batch_size: int = 32
    K: int = 500             # 总迭代数
    lr: float = 1e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ppo_epochs: int = 10
    log_interval: int = 10

    # 网络结构
    input_dim: int = 4
    embed_dim: int = 256
    hidden_dim: int = 256
    critic_hidden: int = 128

    # 成本权重
    alpha: float = 0.5
    beta: float = 0.5

    # 物理参数
    P_t: float = 2.0           # UAV 发射功率 (W)
    P_local: float = 1.0       # 本地计算功率 (W)
    d: float = 550e3           # 卫星距离 (m)
    f_carrier: float = 26.5e9  # 载波频率 (Hz)
    B: float = 100e6           # 信道带宽 (Hz)
    c: float = 3e8             # 光速 (m/s)
    N0: float = 1e-20          # 噪声功率谱密度 (W/Hz)
    f_mec: float = 10e9        # S-MEC 计算频率 (cycles/s)
    f_local: float = 1e9       # 本地计算频率 (cycles/s)
