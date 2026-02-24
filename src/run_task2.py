import os
import argparse
import numpy as np
from drone_show.io_utils import ensure_dir, outputs_dir
from drone_show.targets import make_happy_new_year_targets
from drone_show.assignment import optimal_assignment
from drone_show.trajectory import normalize_to_stage, to_3d, generate_smooth_trajectory_bvp
from drone_show.viz import plot_final_formation, plot_paths, create_animation

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num_drones", type=int, default=150)
    p.add_argument("--out_width", type=int, default=2400)
    p.add_argument("--steps", type=int, default=220)
    p.add_argument("--safe_distance", type=float, default=28.0)
    p.add_argument("--task1_positions", default=None)
    args = p.parse_args()

    out = os.path.join(outputs_dir(), "task2")
    ensure_dir(out)

    task1_pos = args.task1_positions or os.path.join(outputs_dir(), "task1", "task1_final_positions.npy")
    start = np.load(task1_pos)
    start_xy = start[:, :2] if start.shape[1] == 3 else start
    args.num_drones = start_xy.shape[0]

    targets, bg, W, H = make_happy_new_year_targets(
        args.num_drones, args.out_width, 14.0,
        debug_save_path=os.path.join(out, "task2_targets_debug.png")
    )

    start_stage = normalize_to_stage(start_xy, W, H)
    assigned = optimal_assignment(start_stage, targets)

    traj3d = generate_smooth_trajectory_bvp(
        to_3d(start_stage), to_3d(assigned),
        num_steps=args.steps,
        safe_distance=args.safe_distance
    )
    traj = traj3d[:, :, :2]

    np.save(os.path.join(out, "task2_trajectory.npy"), traj3d)
    np.save(os.path.join(out, "task2_final_positions.npy"), traj[-1])

    plot_final_formation(assigned, traj[-1], bg, W, H, os.path.join(out, "task2_final.png"))
    plot_paths(traj, bg, W, H, os.path.join(out, "task2_paths.png"))
    create_animation(traj, bg, W, H, os.path.join(out, "task2.gif"), "Task 2: Happy New Year!")

    print("Saved:", out)

if __name__ == "__main__":
    main()
