import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment
from skimage.morphology import skeletonize
from PIL import Image, ImageDraw, ImageFont


# =============================================================================
# Utilities
# =============================================================================

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def script_dir():
    return os.path.dirname(os.path.abspath(__file__))

def enforce_minimum_spacing(points: np.ndarray, min_dist: float) -> np.ndarray:
    """Greedy spacing filter: keep points at least min_dist apart."""
    if len(points) < 2:
        return points
    kept = [0]
    for i in range(1, len(points)):
        d = np.linalg.norm(points[i] - points[kept], axis=1)
        if np.min(d) >= min_dist:
            kept.append(i)
    return points[np.array(kept)]

def farthest_point_sampling(points: np.ndarray, k: int, start_mode: str = "leftmost") -> np.ndarray:
    """Farthest Point Sampling to spread points uniformly along skeleton."""
    if k >= len(points):
        return points.copy()

    if start_mode == "leftmost":
        idx0 = int(np.argmin(points[:, 0]))
    elif start_mode == "random":
        idx0 = np.random.randint(0, len(points))
    else:
        idx0 = 0

    chosen = [idx0]
    dist2 = np.sum((points - points[idx0]) ** 2, axis=1)

    for _ in range(1, k):
        idx = int(np.argmax(dist2))
        chosen.append(idx)
        new_dist2 = np.sum((points - points[idx]) ** 2, axis=1)
        dist2 = np.minimum(dist2, new_dist2)

    return points[np.array(chosen)]

def optimal_assignment(initial_positions: np.ndarray, target_positions: np.ndarray) -> np.ndarray:
    """Hungarian assignment: returns targets reordered to match drones."""
    cost = np.linalg.norm(initial_positions[:, None, :] - target_positions[None, :, :], axis=2)
    r, c = linear_sum_assignment(cost)
    assigned = target_positions[c]
    print(f"Optimal assignment: avg distance = {cost[r, c].mean():.2f} px")
    return assigned


# =============================================================================
# IMAGE -> TARGET POINTS (SKELETON CENTERLINE)
# =============================================================================

def preprocess_photo_to_ink_mask(gray: np.ndarray) -> np.ndarray:
  
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, ink = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kernel, iterations=2)

    h, w = ink.shape
    ink_copy = ink.copy()
    mask = np.zeros((h + 2, w + 2), np.uint8)

    inv = cv2.bitwise_not(ink_copy)
    cv2.floodFill(inv, mask, (0, 0), 0)
    cleaned = cv2.bitwise_not(inv)

    ink = cv2.bitwise_and(ink, cleaned)
    return ink

def preprocess_rendered_to_ink_mask(gray: np.ndarray) -> np.ndarray:
    ink = (gray < 200).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kernel, iterations=1)
    return ink

def skeleton_targets_from_ink(
    ink: np.ndarray,
    num_drones: int,
    min_spacing_px: float,
    snap_to_skeleton: bool = True,
) -> np.ndarray:
    """
    ink: uint8 mask (0 or 255)
    returns targets in image coordinates (x,y) with origin TOP-LEFT initially.
    """
    skel = skeletonize(ink > 0).astype(np.uint8)

    ys, xs = np.where(skel > 0)
    if len(xs) < max(80, num_drones // 2):
        raise ValueError("Skeleton too small. Try a higher-res image or darker ink.")

    skel_pts = np.column_stack([xs, ys]).astype(np.float64)

    num_labels, labels = cv2.connectedComponents(skel)
    if num_labels > 2:
        keep = np.zeros_like(skel)
        for lab in range(1, num_labels):
            if np.sum(labels == lab) > 120:
                keep[labels == lab] = 1
        ys2, xs2 = np.where(keep > 0)
        if len(xs2) > 0:
            skel_pts = np.column_stack([xs2, ys2]).astype(np.float64)

    targets = farthest_point_sampling(skel_pts, num_drones, start_mode="leftmost")
    targets = enforce_minimum_spacing(targets, min_dist=min_spacing_px)

    if len(targets) < num_drones:
        targets = farthest_point_sampling(skel_pts, num_drones, start_mode="leftmost")
        targets = enforce_minimum_spacing(targets, min_dist=max(6.0, min_spacing_px * 0.8))

    if snap_to_skeleton:
        tree = cKDTree(skel_pts)
        _, nn = tree.query(targets, k=1)
        targets = skel_pts[nn].copy()

    if len(targets) > num_drones:
        targets = targets[:num_drones]
    elif len(targets) < num_drones:
        pad = np.repeat(targets[-1][None, :], num_drones - len(targets), axis=0)
        targets = np.vstack([targets, pad])

    return targets

def load_handwritten_targets(
    image_path: str,
    num_drones: int,
    out_width: int = 2200,
    min_spacing_px: float = 16.0,
    debug_save_path: str = None
):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    scale = out_width / img.shape[1]
    W = out_width
    H = int(img.shape[0] * scale)
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)

    ink = preprocess_photo_to_ink_mask(img)
    targets_tl = skeleton_targets_from_ink(ink, num_drones, min_spacing_px=min_spacing_px)

    targets = targets_tl.copy()
    targets[:, 1] = H - targets[:, 1]

    bg = np.flipud(img)

    if debug_save_path:
        dbg = cv2.cvtColor(np.flipud(img), cv2.COLOR_GRAY2BGR)
        for (x, y) in targets.astype(int):
            cv2.circle(dbg, (int(x), int(y)), 3, (0, 0, 255), -1)
        cv2.imwrite(debug_save_path, dbg)

    return targets, bg, W, H

def render_text_to_image(text: str, width: int, height: int,
                         font_size: int = None,
                         stroke_width: int = 2) -> np.ndarray:
    """
    Render text to grayscale image (white background, black text),
    using a scalable TTF font and auto-fitting size.
    """
    from matplotlib import font_manager

    img = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(img)

    # Robust font discovery
    font_path = None
    try:
        font_path = font_manager.findfont("DejaVu Sans", fallback_to_default=True)
    except Exception:
        pass

    candidates = [
        font_path,
        "DejaVuSans.ttf",
        "LiberationSans-Regular.ttf",
        "Arial.ttf",
    ]
    candidates = [c for c in candidates if c]

    def get_font(sz):
        for c in candidates:
            try:
                return ImageFont.truetype(c, size=sz)
            except Exception:
                continue
        return ImageFont.load_default()

    # Auto-fit font size
    if font_size is None:
        target_w = int(0.92 * width)
        target_h = int(0.75 * height)

        lo, hi = 10, 2000
        best = 200
        while lo <= hi:
            mid = (lo + hi) // 2
            f = get_font(mid)
            bbox = draw.textbbox((0, 0), text, font=f, stroke_width=stroke_width)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            if tw <= target_w and th <= target_h:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1

        font = get_font(best)
    else:
        font = get_font(font_size)

    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_width)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (width - tw) // 2
    y = (height - th) // 2

    draw.text(
        (x, y),
        text,
        fill=0,
        font=font,
        stroke_width=stroke_width,
        stroke_fill=0
    )

    return np.array(img, dtype=np.uint8)


def make_happy_new_year_targets(
    num_drones: int,
    out_width: int = 2400,
    min_spacing_px: float = 14.0,
    debug_save_path: str = None
):
    """
    Create targets for 'HAPPY NEW YEAR' using rendered text -> skeleton centerline targets.
    """
    W = out_width
    H = int(out_width * 0.50)   # was 0.33; give text more vertical room

    # Two-line text is clearer and creates more skeleton pixels
    text = "HAPPY\nNEW YEAR!"

    img = render_text_to_image(
        text, width=W, height=H,
        font_size=None,          # auto-fit
        stroke_width=3           # thicker strokes => denser skeleton
    )

    ink = preprocess_rendered_to_ink_mask(img)

    # Optional: thicken a bit more (helps when num_drones is high)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink = cv2.dilate(ink, kernel, iterations=1)

    targets_tl = skeleton_targets_from_ink(ink, num_drones, min_spacing_px=min_spacing_px)

    targets = targets_tl.copy()
    targets[:, 1] = H - targets[:, 1]

    bg = np.flipud(img)

    if debug_save_path:
        dbg = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)
        for (x, y) in targets.astype(int):
            cv2.circle(dbg, (int(x), int(y)), 3, (0, 0, 255), -1)
        cv2.imwrite(debug_save_path, dbg)

    return targets, bg, W, H



# =============================================================================
# IVP ODE SOLVER (Fixed-step RK4) — OG version (unchanged)
# =============================================================================

def simulate_ivp_rk4(
    x0: np.ndarray,
    xT: np.ndarray,
    T: float = 9.0,
    dt: float = 0.06,
    kp: float = 3.2,
    kd: float = 5.2,
    m: float = 1.0,
    Rsafe: float = 28.0,
    krep: float = 900.0,
    vmax: float = 220.0,
    repel_every: int = 2,
    bounds: tuple = None
):
    N = x0.shape[0]
    steps = int(T / dt) + 1
    t = np.linspace(0, T, steps)

    x = x0.copy().astype(np.float64)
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
        F_attr = kp * (xT - pos)
        F_damp = -kd * vel
        return (F_attr + F_damp + F_rep) / m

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

        x = x + (dt / 6.0) * (k1x + 2 * k2x + 2 * k3x + k4x)
        v = v + (dt / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)

        speed = np.linalg.norm(v, axis=1) + 1e-9
        too_fast = speed > vmax
        if np.any(too_fast):
            scale = (vmax / speed[too_fast])[:, None]
            v[too_fast] = v[too_fast] * scale

        if bounds is not None:
            xmin, xmax, ymin, ymax = bounds
            x[:, 0] = np.clip(x[:, 0], xmin, xmax)
            x[:, 1] = np.clip(x[:, 1], ymin, ymax)

        traj[k] = x

    return t, traj


# =============================================================================
# Visualization
# =============================================================================

def plot_final_formation(targets, final_positions, bg_img, W, H, save_path):
    fig, ax = plt.subplots(figsize=(16, 6), facecolor="white")
    ax.set_facecolor("white")
    ax.imshow(bg_img, cmap="gray", alpha=0.18, origin="lower", extent=[0, W, 0, H])

    ax.scatter(targets[:, 0], targets[:, 1], s=60, c="red", alpha=0.22, label="Targets")
    ax.scatter(final_positions[:, 0], final_positions[:, 1], s=24, c="dodgerblue",
               edgecolors="navy", linewidths=0.6, alpha=0.95, label="Drones")

    ax.set_aspect("equal")
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(save_path, dpi=160, facecolor="white")
    plt.close()
    print(f"Saved: {save_path}")

def plot_trajectory_paths(trajectories, targets, bg_img, W, H, save_path):
    fig, ax = plt.subplots(figsize=(16, 6), facecolor="white")
    ax.set_facecolor("white")
    ax.imshow(bg_img, cmap="gray", alpha=0.18, origin="lower", extent=[0, W, 0, H])

    for i in range(trajectories.shape[1]):
        path = trajectories[:, i, :]
        ax.plot(path[:, 0], path[:, 1], alpha=0.07, linewidth=0.6)

    ax.scatter(trajectories[0, :, 0], trajectories[0, :, 1], s=28, alpha=0.55, label="Start")
    ax.scatter(targets[:, 0], targets[:, 1], s=40, c="red", alpha=0.20, label="Targets")

    ax.set_aspect("equal")
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(save_path, dpi=160, facecolor="white")
    plt.close()
    print(f"Saved: {save_path}")

def create_animation(t, trajectories, targets, bg_img, W, H, save_path, title_prefix):
    fig, ax = plt.subplots(figsize=(16, 6), facecolor="white")
    ax.set_facecolor("white")

    ax.imshow(bg_img, cmap="gray", alpha=0.18, origin="lower", extent=[0, W, 0, H])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.scatter(targets[:, 0], targets[:, 1], s=55, c="red", alpha=0.16, label="Targets")
    drones = ax.scatter([], [], s=24, c="dodgerblue",
                        edgecolors="navy", linewidths=0.6, alpha=0.95, label="Drones")

    title = ax.text(0.5, 0.98, "", transform=ax.transAxes, ha="center", va="top",
                    color="black", fontsize=13)

    def init():
        drones.set_offsets(np.empty((0, 2)))
        title.set_text("")
        return drones, title

    def update(frame):
        drones.set_offsets(trajectories[frame])
        title.set_text(f"{title_prefix} | Time: {t[frame]:.2f}s")
        return drones, title

    anim = FuncAnimation(fig, update, init_func=init, frames=len(t),
                         interval=50, blit=True, repeat=True)

    print(f"Saving animation to {save_path}...")
    anim.save(save_path, writer=PillowWriter(fps=20), dpi=160)
    plt.close()
    print("Animation saved!")


# =============================================================================
# Task 2 helpers: saving trajectories + smooth spline transition (BVP-style)
# =============================================================================

def save_trajectory_to_disk(trajectories: np.ndarray, filename: str, root_dir: str = "results/trajectories") -> str:
    """
    Save trajectories to disk in .npy / .npz / .csv formats.
    trajectories shape: (T, N, D)
    Returns the saved path.
    """
    os.makedirs(root_dir, exist_ok=True)
    path = os.path.join(root_dir, filename)

    ext = os.path.splitext(filename)[1].lower()

    if ext == ".npy":
        np.save(path, trajectories)
        return path

    if ext == ".npz":
        np.savez_compressed(path, trajectories=trajectories)
        return path

    if ext == ".csv":
        T, N, D = trajectories.shape
        flat = trajectories.reshape(T, N * D)
        header = f"shape={T},{N},{D}"
        np.savetxt(path, flat, delimiter=",", header=header, comments="")
        return path

    raise ValueError(f"Unsupported file extension: {ext}")


def load_trajectory_from_disk(filename: str, root_dir: str = "results/trajectories") -> np.ndarray:
    """
    Load trajectories saved by save_trajectory_to_disk.
    """
    path = os.path.join(root_dir, filename)
    ext = os.path.splitext(filename)[1].lower()

    if ext == ".npy":
        return np.load(path, allow_pickle=False)

    if ext == ".npz":
        data = np.load(path)
        return data["trajectories"]

    if ext == ".csv":
        with open(path, "r") as f:
            first_line = f.readline().strip()

        if not first_line.startswith("shape="):
            raise ValueError("CSV trajectory missing shape header")

        shape_str = first_line.replace("shape=", "")
        T, N, D = map(int, shape_str.split(","))

        flat = np.loadtxt(path, delimiter=",", skiprows=1)
        return flat.reshape(T, N, D)

    raise ValueError(f"Unsupported file extension: {ext}")


def to_3d(x: np.ndarray) -> np.ndarray:
    """Ensure (N,3) positions. If input is (N,2), append z=0."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {x.shape}")
    if x.shape[1] == 3:
        return x.astype(np.float64)
    if x.shape[1] == 2:
        z = np.zeros((x.shape[0], 1), dtype=np.float64)
        return np.hstack([x.astype(np.float64), z])
    raise ValueError(f"Expected (N,2) or (N,3), got {x.shape}")


def normalize_to_stage(xy: np.ndarray, W: float, H: float) -> np.ndarray:
    """
    Map any (N,2) cloud into [0,W]x[0,H] by min-max normalization.
    Useful when Task1 stage size differs from Task2 stage.
    """
    xy = xy.astype(np.float64)
    x_min, x_max = float(xy[:, 0].min()), float(xy[:, 0].max())
    y_min, y_max = float(xy[:, 1].min()), float(xy[:, 1].max())

    xn = (xy[:, 0] - x_min) / max(1e-9, (x_max - x_min))
    yn = (xy[:, 1] - y_min) / max(1e-9, (y_max - y_min))
    return np.column_stack([xn * W, yn * H])


def generate_smooth_trajectory_bvp(
    start_pos: np.ndarray,
    end_pos: np.ndarray,
    num_steps: int,
    collision_avoidance: bool = True,
    safe_distance: float = 28.0,
    waypoint_iters: int = 5,
    waypoint_count: int = 3
) -> np.ndarray:
    """
    Smooth trajectory generation using cubic splines through waypoints (BVP-style).
    - start_pos, end_pos: (N,3) or (N,2)
    - returns: (T, N, 3)

    IMPORTANT: safe_distance depends on coordinate scale.
      For W~2400 pixels, 18-35 is typical.
    """
    from scipy.interpolate import CubicSpline

    start_pos = to_3d(start_pos)
    end_pos = to_3d(end_pos)

    num_agents = start_pos.shape[0]
    traj = np.zeros((num_steps, num_agents, 3), dtype=np.float64)

    if not collision_avoidance:
        t = np.linspace(0, 1, num_steps)
        for a in range(num_agents):
            for dim in range(3):
                cs = CubicSpline([0, 1], [start_pos[a, dim], end_pos[a, dim]], bc_type="clamped")
                traj[:, a, dim] = cs(t)
        return traj

    # Waypoints: start + K intermediate + end
    K = int(waypoint_count)
    t_way = np.linspace(0, 1, K + 2)

    way = np.zeros((K + 2, num_agents, 3), dtype=np.float64)
    way[0] = start_pos
    way[-1] = end_pos

    # Initialize intermediates linearly
    for i in range(1, K + 1):
        alpha = t_way[i]
        way[i] = (1 - alpha) * start_pos + alpha * end_pos

    # Simple repulsion at each waypoint slice
    for _ in range(int(waypoint_iters)):
        for wp in range(1, K + 1):
            P = way[wp]  # (N,3)
            for i in range(num_agents):
                rep = np.zeros(3, dtype=np.float64)
                diff = P[i] - P  # (N,3)
                dist = np.linalg.norm(diff, axis=1)
                for j in range(num_agents):
                    if i == j:
                        continue
                    d = dist[j]
                    if 1e-9 < d < safe_distance:
                        rep += 0.5 * (safe_distance - d) * (diff[j] / d)
                way[wp, i] += rep

    # Spline through waypoints
    t = np.linspace(0, 1, num_steps)
    for a in range(num_agents):
        for dim in range(3):
            cs = CubicSpline(t_way, way[:, a, dim], bc_type="clamped")
            traj[:, a, dim] = cs(t)

    return traj


def create_animation_xy(
    trajectories_xy: np.ndarray,
    targets_xy: np.ndarray,
    bg_img: np.ndarray,
    W: int,
    H: int,
    save_path: str,
    title_prefix: str = "Task 2"
):
    """
    Convenience animation for spline trajectory (no 't' needed).
    trajectories_xy: (T,N,2)
    """
    fig, ax = plt.subplots(figsize=(16, 6), facecolor="white")
    ax.set_facecolor("white")

    ax.imshow(bg_img, cmap="gray", alpha=0.18, origin="lower", extent=[0, W, 0, H])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.scatter(targets_xy[:, 0], targets_xy[:, 1], s=55, c="red", alpha=0.16, label="Targets")
    drones = ax.scatter([], [], s=24, c="dodgerblue",
                        edgecolors="navy", linewidths=0.6, alpha=0.95, label="Drones")

    title = ax.text(0.5, 0.98, "", transform=ax.transAxes, ha="center", va="top",
                    color="black", fontsize=13)

    def init():
        drones.set_offsets(np.empty((0, 2)))
        title.set_text("")
        return drones, title

    def update(frame):
        drones.set_offsets(trajectories_xy[frame])
        title.set_text(f"{title_prefix} | Frame {frame}")
        return drones, title

    anim = FuncAnimation(fig, update, init_func=init, frames=trajectories_xy.shape[0],
                         interval=50, blit=True, repeat=True)

    print(f"Saving animation to {save_path}...")
    anim.save(save_path, writer=PillowWriter(fps=20), dpi=160)
    plt.close()
    print("Animation saved!")