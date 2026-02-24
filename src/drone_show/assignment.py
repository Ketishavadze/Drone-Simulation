import numpy as np
from scipy.optimize import linear_sum_assignment

def optimal_assignment(x0: np.ndarray, targets: np.ndarray) -> np.ndarray:
    cost = np.linalg.norm(x0[:, None, :] - targets[None, :, :], axis=2)
    r, c = linear_sum_assignment(cost)
    assigned = targets[c]
    print(f"Optimal assignment: avg distance = {cost[r, c].mean():.2f} px")
    return assigned
