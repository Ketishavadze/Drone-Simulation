import cv2
import numpy as np

def generate_synthetic_video(save_path: str, W: int, H: int, frames: int = 260, fps: int = 20, radius: int = 30):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(save_path, fourcc, fps, (W, H))
    if not out.isOpened():
        raise RuntimeError("cv2.VideoWriter failed to open.")

    centers = []
    t = np.linspace(0, 2*np.pi, frames)
    cx0, cy0 = W * 0.5, H * 0.5
    ax, ay = W * 0.28, H * 0.20

    for k in range(frames):
        cx = cx0 + ax * np.sin(t[k])
        cy = cy0 + ay * np.sin(2 * t[k])
        centers.append((cx, cy))
        frame = np.full((H, W, 3), 255, dtype=np.uint8)
        cv2.circle(frame, (int(cx), int(cy)), radius, (0, 0, 0), -1)
        out.write(frame)

    out.release()
    return np.array(centers, dtype=np.float64), fps


def build_targets_translation_only(template_points, centers, out_H):
    p = template_points.copy()
    rel = p - p.mean(axis=0)

    F = len(centers)
    N = p.shape[0]
    xT = np.zeros((F, N, 2), dtype=np.float64)

    for k in range(F):
        cx, cy = centers[k]
        xT[k] = rel + np.array([cx, out_H - cy], dtype=np.float64)

    return xT
