import numpy as np
from env import TaskOffloadEnv
from config import Config


def greedy(tasks: np.ndarray, env: TaskOffloadEnv):
    """
    Greedy 基线：逐任务比较本地与卸载成本，选较小的。
    tasks: (N, 4) 状态矩阵（与 env 当前状态对应）
    返回: (actions, total_cost)
    """
    cost_loc, cost_off = env.get_individual_costs()
    N = len(cost_loc)
    actions = [0 if cost_loc[n] <= cost_off[n] else 1 for n in range(N)]
    total_cost = env.compute_total_cost(actions)
    return actions, total_cost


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
