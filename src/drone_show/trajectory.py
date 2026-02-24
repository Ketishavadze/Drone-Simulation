import os
import numpy as np
from scipy.interpolate import CubicSpline

def to_3d(x: np.ndarray) -> np.ndarray:
    if x.shape[1] == 3:
        return x.astype(np.float64)
    if x.shape[1] == 2:
        return np.hstack([x.astype(np.float64), np.zeros((x.shape[0], 1), dtype=np.float64)])
    raise ValueError(f"Expected (N,2) or (N,3), got {x.shape}")

def normalize_to_stage(xy: np.ndarray, W: float, H: float) -> np.ndarray:
    xy = xy.astype(np.float64)
    x_min, x_max = float(xy[:, 0].min()), float(xy[:, 0].max())
    y_min, y_max = float(xy[:, 1].min()), float(xy[:, 1].max())
    xn = (xy[:, 0] - x_min) / max(1e-9, (x_max - x_min))
    yn = (xy[:, 1] - y_min) / max(1e-9, (y_max - y_min))
    return np.column_stack([xn * W, yn * H])

def generate_smooth_trajectory_bvp(start_pos, end_pos, num_steps,
                                  safe_distance=28.0, waypoint_iters=5, waypoint_count=3):
    start_pos = to_3d(start_pos)
    end_pos = to_3d(end_pos)

    N = start_pos.shape[0]
    T = num_steps
    K = int(waypoint_count)
    t_way = np.linspace(0, 1, K + 2)

    way = np.zeros((K + 2, N, 3), dtype=np.float64)
    way[0] = start_pos
    way[-1] = end_pos

    for i in range(1, K + 1):
        a = t_way[i]
        way[i] = (1 - a) * start_pos + a * end_pos

    for _ in range(int(waypoint_iters)):
        for wp in range(1, K + 1):
            P = way[wp]
            for i in range(N):
                rep = np.zeros(3, dtype=np.float64)
                diff = P[i] - P
                dist = np.linalg.norm(diff, axis=1)
                for j in range(N):
                    if i == j:
                        continue
                    d = dist[j]
                    if 1e-9 < d < safe_distance:
                        rep += 0.5 * (safe_distance - d) * (diff[j] / d)
                way[wp, i] += rep

    traj = np.zeros((T, N, 3), dtype=np.float64)
    t = np.linspace(0, 1, T)
    for a in range(N):
        for dim in range(3):
            cs = CubicSpline(t_way, way[:, a, dim], bc_type="clamped")
            traj[:, a, dim] = cs(t)

    return traj

def save_trajectory(trajectories: np.ndarray, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, trajectories)
