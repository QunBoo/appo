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
    HEFT 简化基线：按优先级（由状态第3列表示）降序，
    前 N//2 高优先级任务卸载，其余本地。
    tasks: (N, 4) 状态矩阵
    返回: (actions, total_cost)
    """
    N = tasks.shape[0]
    # 状态第 2 列是归一化后的优先级（见 env.reset()）
    priority_scores = tasks[:, 2]
    priority_order = np.argsort(-priority_scores)   # 降序索引

    actions = [0] * N
    for i in priority_order[:N // 2]:
        actions[i] = 1

    total_cost = env.compute_total_cost(actions)
    return actions, total_cost


def round_robin(tasks: np.ndarray, env: TaskOffloadEnv):
    """
    Round Robin 基线：偶数索引卸载，奇数索引本地。
    tasks: (N, 4) 状态矩阵
    返回: (actions, total_cost)
    """
    N = tasks.shape[0]
    actions = [n % 2 for n in range(N)]
    total_cost = env.compute_total_cost(actions)
    return actions, total_cost
