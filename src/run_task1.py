import os
import argparse
import numpy as np
from drone_show.io_utils import ensure_dir, outputs_dir, assets_dir
from drone_show.targets import load_handwritten_targets
from drone_show.assignment import optimal_assignment
from drone_show.dynamics import simulate_ivp_rk4
from drone_show.viz import plot_final_formation, plot_paths, create_animation

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--handwritten_path", default=os.path.join(assets_dir(), "Shavadze_handwritten.png"))
    p.add_argument("--num_drones", type=int, default=150)
    p.add_argument("--out_width", type=int, default=2200)
    args = p.parse_args()

    out = os.path.join(outputs_dir(), "task1")
    ensure_dir(out)

    targets, bg, W, H = load_handwritten_targets(
        args.handwritten_path, args.num_drones, args.out_width, 16.0,
        debug_save_path=os.path.join(out, "task1_targets_debug.png")
    )

    x_min, x_max = targets[:, 0].min(), targets[:, 0].max()
    y_center = float(targets[:, 1].mean())
    x0 = np.column_stack([
        np.linspace(x_min, x_max, args.num_drones),
        np.ones(args.num_drones) * (y_center - 0.30 * H)
    ])

    xT = optimal_assignment(x0, targets)
    t, traj = simulate_ivp_rk4(x0, xT, T=9.0, dt=0.06, kp=3.2, kd=5.2, bounds=(0, W, 0, H))

    np.save(os.path.join(out, "task1_final_positions.npy"), traj[-1])
    np.save(os.path.join(out, "task1_assigned_targets.npy"), xT)

    plot_final_formation(xT, traj[-1], bg, W, H, os.path.join(out, "task1_final.png"))
    plot_paths(traj, bg, W, H, os.path.join(out, "task1_paths.png"))
    create_animation(traj, bg, W, H, os.path.join(out, "task1.gif"), "Task 1: SHAVADZE")

    print("Saved:", out)

if __name__ == "__main__":
    main()
