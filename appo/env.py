import numpy as np
from math import pi, log2
from config import Config


def generate_dag(N: int, rng: np.random.Generator):
    """
    生成随机 DAG：
    - S_n: 数据大小 [100, 500] KB
    - C_n: 计算量 [1e8, 1e9] cycles
    - 依赖边：拓扑序生成法保证无环
    返回:
        tasks: (N, 4) — [S_n, C_n, pred_mask_float, succ_mask_float]
                        pred/succ_mask 用于优先级计算，暂存原始列表
        adj: list of sets，adj[i] = {后继节点索引...}
    """
    S = rng.uniform(100, 500, size=N)    # KB
    C = rng.uniform(1e8, 1e9, size=N)   # cycles

    # 拓扑序生成有向边（i -> j 意味着 i < j）
    adj = [set() for _ in range(N)]     # 后继
    pred = [set() for _ in range(N)]    # 前驱
    for i in range(N):
        for j in range(i + 1, N):
            if rng.random() < 0.3:
                adj[i].add(j)
                pred[j].add(i)

    return S, C, adj, pred


def compute_priority(N: int, S: np.ndarray, C: np.ndarray,
                     adj: list, cfg: Config) -> np.ndarray:
    """
    计算 upward rank 优先级：
        priority(v) = COST(v) + max(priority(succ) for succ in successors(v))
    COST(v) 用平均（本地/卸载各50%）作为节点代价估算。
    返回 priority 数组 (N,)。
    """
    # 先计算每个任务的估计平均成本用于 rank
    R = _compute_rate(cfg)
    cost_off = (S * 1024 * 8 / R + C / cfg.f_mec)  # 时延部分
    cost_loc = C / cfg.f_local
    node_cost = (cost_off + cost_loc) / 2.0          # 简单平均

    priority = np.zeros(N)
    computed = [False] * N

    def _rank(v):
        if computed[v]:
            return priority[v]
        if not adj[v]:
            priority[v] = node_cost[v]
        else:
            priority[v] = node_cost[v] + max(_rank(u) for u in adj[v])
        computed[v] = True
        return priority[v]

    for v in range(N):
        _rank(v)

    return priority


def _compute_rate(cfg: Config) -> float:
    """Shannon 信道速率 (bps)"""
    L = (4 * pi * cfg.d * cfg.f_carrier / cfg.c) ** 2
    snr = cfg.P_t / (L * cfg.N0)
    R = cfg.B * log2(1 + snr)
    return R


def compute_cost_single(S_n: float, C_n: float, action: int,
                        cfg: Config, R: float):
    """
    计算单个任务的成本。
    S_n: 数据大小 (KB)
    C_n: 计算量 (cycles)
    action: 0=本地, 1=卸载
    返回 (T, E, cost)
    """
    if action == 1:
        S_bits = S_n * 1024 * 8        # KB → bits
        T_trans = S_bits / R
        T_comp = C_n / cfg.f_mec
        T = T_trans + T_comp
        E = cfg.P_t * T_trans
    else:
        T = C_n / cfg.f_local
        E = cfg.P_local * T

    cost = cfg.alpha * T + cfg.beta * E
    return T, E, cost


class TaskOffloadEnv:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.N = cfg.N
        self.rng = np.random.default_rng(seed=None)
        self.R = _compute_rate(cfg)
        self._S = None
        self._C = None
        self._adj = None
        self._pred = None
        self._state = None      # 线性化后的 (N, 4)

    def reset(self) -> np.ndarray:
        """重新生成 DAG，返回按优先级降序线性化的状态 (N, 4)"""
        S, C, adj, pred = generate_dag(self.N, self.rng)
        priority = compute_priority(self.N, S, C, adj, self.cfg)

        # 按优先级降序排列
        order = np.argsort(-priority)
        S_sorted = S[order]
        C_sorted = C[order]

        # 特征归一化以利于网络学习
        S_norm = S_sorted / 500.0       # [0,1]
        C_norm = C_sorted / 1e9         # [0,1]
        priority_norm = priority[order] / (priority.max() + 1e-8)

        # 构造状态矩阵 (N, 4): [S_norm, C_norm, priority_norm, task_idx_norm]
        task_idx = np.arange(self.N) / self.N
        state = np.stack([S_norm, C_norm, priority_norm, task_idx], axis=1)

        # 保存原始值供成本计算
        self._S = S_sorted
        self._C = C_sorted
        self._state = state
        return state.astype(np.float32)

    def step(self, actions) -> tuple:
        """
        actions: 长度 N 的序列，0=本地, 1=卸载
        返回: (reward, next_state, done)
            reward = -total_cost
            next_state = None（单步 episode）
            done = True
        """
        actions = np.asarray(actions, dtype=int)
        total_cost = self._compute_total_cost_raw(actions)
        reward = -total_cost
        return reward, None, True

    def compute_total_cost(self, actions) -> float:
        """给定 actions 计算总成本（供基线使用）"""
        actions = np.asarray(actions, dtype=int)
        return self._compute_total_cost_raw(actions)

    def _compute_total_cost_raw(self, actions: np.ndarray) -> float:
        total = 0.0
        for n in range(self.N):
            _, _, cost = compute_cost_single(
                self._S[n], self._C[n], actions[n], self.cfg, self.R
            )
            total += cost
        return total

    def compute_task_costs(self, actions) -> np.ndarray:
        """返回每个任务的成本 (N,)"""
        actions = np.asarray(actions, dtype=int)
        costs = np.zeros(self.N)
        for n in range(self.N):
            _, _, costs[n] = compute_cost_single(
                self._S[n], self._C[n], actions[n], self.cfg, self.R
            )
        return costs

    def get_individual_costs(self):
        """
        返回每个任务在两种策略下的成本，供 Greedy 使用。
        返回: cost_loc (N,), cost_off (N,)
        """
        cost_loc = np.zeros(self.N)
        cost_off = np.zeros(self.N)
        for n in range(self.N):
            _, _, cost_loc[n] = compute_cost_single(
                self._S[n], self._C[n], 0, self.cfg, self.R
            )
            _, _, cost_off[n] = compute_cost_single(
                self._S[n], self._C[n], 1, self.cfg, self.R
            )
        return cost_loc, cost_off
