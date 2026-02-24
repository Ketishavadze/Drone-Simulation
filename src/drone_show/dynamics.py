import numpy as np
from scipy.spatial import cKDTree

def simulate_ivp_rk4(x0, xT, T=9.0, dt=0.06, kp=3.2, kd=5.2, m=1.0,
                     Rsafe=28.0, krep=900.0, vmax=220.0, repel_every=2, bounds=None):
    N = x0.shape[0]
    steps = int(T / dt) + 1
    t = np.linspace(0, T, steps)

    x = x0.astype(np.float64).copy()
    v = np.zeros_like(x)
    traj = np.zeros((steps, N, 2), dtype=np.float64)
    traj[0] = x

    cached_rep = np.zeros_like(x)

    def repulsion_force(pos):
        tree = cKDTree(pos)
        pairs = tree.query_pairs(r=Rsafe)
        F = np.zeros_like(pos)
        for i, j in pairs:
            diff = pos[i] - pos[j]
            dist = np.linalg.norm(diff)
            if dist < 1e-6:
                continue
            f = krep * diff / (dist ** 3)
            F[i] += f
            F[j] -= f
        return F

    def accel(pos, vel, F_rep):
        return (kp * (xT - pos) - kd * vel + F_rep) / m

    for k in range(1, steps):
        if repel_every > 0 and (k % repel_every == 0):
            cached_rep = repulsion_force(x)

        a1 = accel(x, v, cached_rep)
        k1x, k1v = v, a1

        a2 = accel(x + 0.5 * dt * k1x, v + 0.5 * dt * k1v, cached_rep)
        k2x, k2v = v + 0.5 * dt * k1v, a2

        a3 = accel(x + 0.5 * dt * k2x, v + 0.5 * dt * k2v, cached_rep)
        k3x, k3v = v + 0.5 * dt * k2v, a3

        a4 = accel(x + dt * k3x, v + dt * k3v, cached_rep)
        k4x, k4v = v + dt * k3v, a4

        x = x + (dt / 6.0) * (k1x + 2*k2x + 2*k3x + k4x)
        v = v + (dt / 6.0) * (k1v + 2*k2v + 2*k3v + k4v)

        speed = np.linalg.norm(v, axis=1) + 1e-9
        too_fast = speed > vmax
        if np.any(too_fast):
            v[too_fast] *= (vmax / speed[too_fast])[:, None]

        if bounds is not None:
            xmin, xmax, ymin, ymax = bounds
            x[:, 0] = np.clip(x[:, 0], xmin, xmax)
            x[:, 1] = np.clip(x[:, 1], ymin, ymax)

        traj[k] = x

    return t, traj


def simulate_rk4_timevarying(x0, xT_series, dt=0.06, kp=3.0, kd=5.2, m=1.0,
                             Rsafe=28.0, krep=900.0, vmax=220.0, repel_every=2, bounds=None):
    steps, N, _ = xT_series.shape
    t = np.arange(steps) * dt

    x = x0.astype(np.float64).copy()
    v = np.zeros_like(x)
    traj = np.zeros((steps, N, 2), dtype=np.float64)
    traj[0] = x

    cached_rep = np.zeros_like(x)

    def repulsion_force(pos):
        tree = cKDTree(pos)
        pairs = tree.query_pairs(r=Rsafe)
        F = np.zeros_like(pos)
        for i, j in pairs:
            diff = pos[i] - pos[j]
            dist = np.linalg.norm(diff)
            if dist < 1e-6:
                continue
            f = krep * diff / (dist ** 3)
            F[i] += f
            F[j] -= f
        return F

    def accel(pos, vel, F_rep, xT_k):
        return (kp * (xT_k - pos) - kd * vel + F_rep) / m

    for k in range(1, steps):
        xT_k = xT_series[k]

        if repel_every > 0 and (k % repel_every == 0):
            cached_rep = repulsion_force(x)

        a1 = accel(x, v, cached_rep, xT_k)
        k1x, k1v = v, a1

        a2 = accel(x + 0.5 * dt * k1x, v + 0.5 * dt * k1v, cached_rep, xT_k)
        k2x, k2v = v + 0.5 * dt * k1v, a2

        a3 = accel(x + 0.5 * dt * k2x, v + 0.5 * dt * k2v, cached_rep, xT_k)
        k3x, k3v = v + 0.5 * dt * k2v, a3

        a4 = accel(x + dt * k3x, v + dt * k3v, cached_rep, xT_k)
        k4x, k4v = v + dt * k3v, a4

        x = x + (dt / 6.0) * (k1x + 2*k2x + 2*k3x + k4x)
        v = v + (dt / 6.0) * (k1v + 2*k2v + 2*k3v + k4v)

        speed = np.linalg.norm(v, axis=1) + 1e-9
        too_fast = speed > vmax
        if np.any(too_fast):
            v[too_fast] *= (vmax / speed[too_fast])[:, None]

        if bounds is not None:
            xmin, xmax, ymin, ymax = bounds
            x[:, 0] = np.clip(x[:, 0], xmin, xmax)
            x[:, 1] = np.clip(x[:, 1], ymin, ymax)

        traj[k] = x

    return t, traj
