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
ratios = cost_loc / cost_off
print(f"成本比值范围: min={ratios.min():.2f}x, max={ratios.max():.2f}x, mean={ratios.mean():.2f}x")
