import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager
from skimage.morphology import skeletonize
from scipy.spatial import cKDTree


def enforce_minimum_spacing(points: np.ndarray, min_dist: float) -> np.ndarray:
    if len(points) < 2:
        return points
    kept = [0]
    for i in range(1, len(points)):
        d = np.linalg.norm(points[i] - points[kept], axis=1)
        if np.min(d) >= min_dist:
            kept.append(i)
    return points[np.array(kept)]


def farthest_point_sampling(points: np.ndarray, k: int, start_mode: str = "leftmost") -> np.ndarray:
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


def preprocess_photo_to_ink_mask(gray: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, ink = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kernel, iterations=2)

    h, w = ink.shape
    mask = np.zeros((h + 2, w + 2), np.uint8)
    inv = cv2.bitwise_not(ink)
    cv2.floodFill(inv, mask, (0, 0), 0)
    cleaned = cv2.bitwise_not(inv)

    return cv2.bitwise_and(ink, cleaned)


def preprocess_rendered_to_ink_mask(gray: np.ndarray) -> np.ndarray:
    ink = (gray < 200).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kernel, iterations=1)
    return ink


def skeleton_targets_from_ink(ink: np.ndarray, num_drones: int, min_spacing_px: float, snap_to_skeleton: bool = True) -> np.ndarray:
    skel = skeletonize(ink > 0).astype(np.uint8)
    ys, xs = np.where(skel > 0)

    if len(xs) < max(80, num_drones // 2):
        raise ValueError("Skeleton too small. Increase resolution / stroke width / dilation.")

    skel_pts = np.column_stack([xs, ys]).astype(np.float64)

    num_labels, labels = cv2.connectedComponents(skel)
    if num_labels > 2:
        counts = np.bincount(labels.ravel())
        comp_ids = np.arange(len(counts))[1:]
        comp_sizes = counts[1:]

        total = max(1, int(comp_sizes.sum()))
        min_keep = max(30, int(0.002 * len(skel_pts)))

        keep_mask = comp_sizes >= min_keep
        if keep_mask.sum() < 3:
            order = np.argsort(-comp_sizes)
            topk = min(12, len(order))
            keep_ids = comp_ids[order[:topk]]
        else:
            keep_ids = comp_ids[keep_mask]

        keep = np.zeros_like(skel, dtype=np.uint8)
        for lab in keep_ids:
            keep[labels == lab] = 1

        ys2, xs2 = np.where(keep > 0)
        if len(xs2) >= max(80, num_drones // 2):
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


def load_handwritten_targets(image_path: str, num_drones: int, out_width: int, min_spacing_px: float, debug_save_path: str | None):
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
        dbg = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)
        for (x, y) in targets.astype(int):
            cv2.circle(dbg, (int(x), int(y)), 3, (0, 0, 255), -1)
        cv2.imwrite(debug_save_path, dbg)

    return targets, bg, W, H


def render_text_to_image(text: str, width: int, height: int, font_size: int | None = None, stroke_width: int = 3) -> np.ndarray:
    img = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(img)

    font_path = None
    try:
        font_path = font_manager.findfont("DejaVu Sans", fallback_to_default=True)
    except Exception:
        pass

    candidates = [c for c in [font_path, "DejaVuSans.ttf", "LiberationSans-Regular.ttf", "Arial.ttf"] if c]

    def get_font(sz: int):
        for c in candidates:
            try:
                return ImageFont.truetype(c, size=sz)
            except Exception:
                continue
        return ImageFont.load_default()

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

    draw.multiline_text((x, y), text, fill=0, font=font, align="center",
                        stroke_width=stroke_width, stroke_fill=0)

    return np.array(img, dtype=np.uint8)


def make_happy_new_year_targets(num_drones: int, out_width: int, min_spacing_px: float, debug_save_path: str | None):
    W = out_width
    H = int(out_width * 0.50)
    text = "HAPPY\nNEW YEAR!"

    img = render_text_to_image(text, width=W, height=H, font_size=None, stroke_width=3)
    ink = preprocess_rendered_to_ink_mask(img)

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
