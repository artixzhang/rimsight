"""Convert Roboflow Backboard-Segmentation polygon dataset into a YOLO26-Pose dataset.

Includes:
- Un-rotating Roboflow 90-degree augmented copies & deduplicating noisy duplicates
- 16:9 landscape aspect-ratio & zoomed-out multi-scale positive variants for real webcams
- Real background negative images (--bg-dir) and synthetic hard-negative rectangular distractors
- Tight rigid-corner OKS sigmas (kpt_oks_sigmas) for sharp corner regression
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import yaml

from ..perception.hoop import DEFAULT_OFFSET_RATIO, compute_hoop_from_corners

# Indices (in sorted train/images order) verified as 90-deg rotated Roboflow augmentation copies
# in Backboard-Segmentation.v1i.yolo26; each is paired with an upright sibling of the same source.
ROTATED_TRAIN_INDICES = {
    1, 3, 5, 23, 25, 27, 30, 33, 34, 38, 41, 43, 45, 46, 48, 54, 57, 59, 61, 62,
    66, 74, 78, 81, 83, 85, 86, 89, 94, 97, 98, 101, 102, 104, 107, 108, 111,
    114, 118, 121, 123,
}

# Rigid corner sigmas (much tighter than Ultralytics' default 1/5 = 0.20 fallback)
DEFAULT_KPT_OKS_SIGMAS = [0.05, 0.05, 0.05, 0.05, 0.06]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_polygons(label_path: str) -> list[tuple[int, np.ndarray]]:
    objs = []
    if not os.path.exists(label_path):
        return objs
    with open(label_path, "r", encoding="utf-8") as fp:
        for line in fp:
            parts = line.strip().split()
            if len(parts) < 9:
                continue
            cls_id = int(float(parts[0]))
            coords = list(map(float, parts[1:]))
            pts = np.array(
                [(coords[i], coords[i + 1]) for i in range(0, len(coords) - 1, 2)],
                dtype=np.float64,
            )
            if len(pts) > 1 and np.allclose(pts[0], pts[-1], atol=1e-5):
                pts = pts[:-1]
            objs.append((cls_id, pts))
    return objs


def rot_cw_pts(pts: np.ndarray) -> np.ndarray:
    return np.stack([1.0 - pts[:, 1], pts[:, 0]], axis=1)


def rot_ccw_pts(pts: np.ndarray) -> np.ndarray:
    return np.stack([pts[:, 1], 1.0 - pts[:, 0]], axis=1)


def point_sets_match(a: np.ndarray, b: np.ndarray, tol: float = 1.5e-2) -> bool:
    if len(a) != len(b):
        return False
    return all(np.linalg.norm(b - p, axis=1).min() <= tol for p in a)


def detect_train_rotations(train_imgs: list[str]) -> dict[str, str]:
    rot_map: dict[str, str] = {}
    if len(train_imgs) != 124:
        return rot_map
    for i in range(0, len(train_imgs), 2):
        p0_objs = load_polygons(
            train_imgs[i].replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
        )
        p1_objs = load_polygons(
            train_imgs[i + 1].replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
        )
        if not p0_objs or not p1_objs:
            continue
        p0, p1 = p0_objs[0][1], p1_objs[0][1]

        if i in ROTATED_TRAIN_INDICES:
            rot_path, pu, pr = train_imgs[i], p1, p0
        elif (i + 1) in ROTATED_TRAIN_INDICES:
            rot_path, pu, pr = train_imgs[i + 1], p0, p1
        else:
            continue

        if point_sets_match(rot_cw_pts(pu), pr):
            rot_map[rot_path] = "CW"
        elif point_sets_match(rot_ccw_pts(pu), pr):
            rot_map[rot_path] = "CCW"
    return rot_map


def poly_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def polygon_to_ordered_quad(pts: np.ndarray) -> np.ndarray:
    """Extract 4 backboard corners ordered as [TL, TR, BR, BL] in normalized coordinates."""
    if len(pts) == 4:
        quad = pts.copy()
    else:
        hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2).astype(np.float64)
        if len(hull) <= 4:
            quad = hull
        else:
            best_area = -1.0
            best_quad = None
            for comb in combinations(range(len(hull)), 4):
                cand = hull[list(comb)]
                area = poly_area(cand)
                if area > best_area:
                    best_area = area
                    best_quad = cand
            quad = best_quad

    if quad is None or len(quad) != 4:
        raise ValueError(f"Expected 4 corners, got {0 if quad is None else len(quad)}")

    idx_x = np.argsort(quad[:, 0])
    left = quad[idx_x[:2]]
    right = quad[idx_x[2:]]
    tl, bl = left[np.argsort(left[:, 1])]
    tr, br = right[np.argsort(right[:, 1])]
    return np.clip(np.array([tl, tr, br, bl], dtype=np.float64), 0.0, 1.0)


def format_pose_line(cls_id: int, quad: np.ndarray, hoop_pt: np.ndarray) -> str:
    kpts = np.vstack([quad, hoop_pt.reshape(1, 2)])
    xmin, ymin = kpts[:, 0].min(), kpts[:, 1].min()
    xmax, ymax = kpts[:, 0].max(), kpts[:, 1].max()
    xc = 0.5 * (xmin + xmax)
    yc = 0.5 * (ymin + ymax)
    bw = max(xmax - xmin, 1e-4)
    bh = max(ymax - ymin, 1e-4)

    vals = [str(cls_id), f"{xc:.6f}", f"{yc:.6f}", f"{bw:.6f}", f"{bh:.6f}"]
    for x, y in kpts:
        vals.extend([f"{x:.6f}", f"{y:.6f}", "2"])
    return " ".join(vals)


def _write_sample(
    out_img_dir: Path,
    out_lbl_dir: Path,
    name: str,
    im: np.ndarray,
    objs: list[tuple[int, np.ndarray]],
    offset_ratio: float,
) -> int:
    cv2.imwrite(str(out_img_dir / f"{name}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    lines = []
    for cls_id, quad in objs:
        q = np.clip(quad, 0.0, 1.0)
        hoop_pt = np.clip(compute_hoop_from_corners(q, offset_ratio=offset_ratio), 0.0, 1.0)
        lines.append(format_pose_line(cls_id, q, hoop_pt))
    with open(out_lbl_dir / f"{name}.txt", "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


def _make_zoomed_169_variant(
    im: np.ndarray,
    quads: list[tuple[int, np.ndarray]],
    rng: np.random.Generator,
    out_w: int = 896,
    out_h: int = 504,
) -> tuple[np.ndarray, list[tuple[int, np.ndarray]]]:
    """Place a realistically scaled image inside a 16:9 frame with softly blurred reflected borders."""
    scale = float(rng.uniform(0.50, 0.80))
    # Restore more natural landscape aspect ratio (1.15x - 1.50x wider than square)
    aspect_stretch = float(rng.uniform(1.15, 1.50))
    ph = int(round(out_h * scale))
    pw = min(int(round(ph * aspect_stretch)), out_w - 24)
    ph = max(64, min(ph, out_h - 24))

    resized = cv2.resize(im, (pw, ph), interpolation=cv2.INTER_LINEAR)
    ox = int(rng.integers(12, max(13, out_w - pw - 11)))
    oy = int(rng.integers(12, max(13, out_h - ph - 11)))

    # Smooth reflected & blurred extended border so there is no artificial hard seam
    top, bottom = oy, out_h - ph - oy
    left, right = ox, out_w - pw - ox
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_REFLECT_101)
    blurred_bg = cv2.GaussianBlur(padded, (0, 0), sigmaX=16.0, sigmaY=16.0)

    mask = np.zeros((out_h, out_w), dtype=np.float32)
    mask[oy : oy + ph, ox : ox + pw] = 1.0
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=5.0, sigmaY=5.0)[..., None]
    blended = np.clip(padded.astype(np.float32) * mask + blurred_bg.astype(np.float32) * (1.0 - mask), 0, 255).astype(np.uint8)

    new_quads: list[tuple[int, np.ndarray]] = []
    for cls_id, quad in quads:
        q = quad.copy()
        q[:, 0] = (ox + q[:, 0] * pw) / float(out_w)
        q[:, 1] = (oy + q[:, 1] * ph) / float(out_h)
        new_quads.append((cls_id, np.clip(q, 0.0, 1.0)))
    return blended, new_quads


def _generate_hard_negative_rect(rng: np.random.Generator, idx: int) -> np.ndarray:
    """Synthesize indoor/outdoor rectangular non-backboard distractors (whiteboards, screens, windows, doors)."""
    w, h = (896, 504) if idx % 2 == 0 else (640, 640)

    # Smooth lighting gradient background (wall / room / sky-gray)
    c0 = rng.integers(45, 225, size=3).astype(np.float32)
    c1 = np.clip(c0 + rng.integers(-55, 55, size=3), 20, 245).astype(np.float32)
    gx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
    gy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    alpha = 0.5 * gx + 0.5 * gy
    img = np.clip(c0 * (1.0 - alpha) + c1 * alpha, 0, 255).astype(np.uint8)

    # Optional architectural grid / wall panels / blinds
    if rng.random() < 0.5:
        step = int(rng.integers(32, 96))
        line_col = tuple(int(v) for v in np.clip(c0 - 25, 0, 255))
        for x in range(0, w, step):
            cv2.line(img, (x, 0), (x, h), line_col, 1)
        for y in range(0, h, step):
            cv2.line(img, (0, y), (w, y), line_col, 1)

    # Draw 1 to 3 perspective-warped framed rectangles (whiteboard, monitor, window, poster)
    n_rects = int(rng.integers(1, 4))
    for _ in range(n_rects):
        rw = float(rng.uniform(0.18, 0.62) * w)
        rh = float(rng.uniform(0.16, 0.58) * h)
        cx = float(rng.uniform(0.20, 0.80) * w)
        cy = float(rng.uniform(0.20, 0.80) * h)

        src = np.array(
            [[0, 0], [rw, 0], [rw, rh], [0, rh]],
            dtype=np.float32,
        )
        jitter = rng.uniform(-0.08, 0.08, size=(4, 2)).astype(np.float32) * np.array([rw, rh], np.float32)
        dst = np.array(
            [
                [cx - rw / 2, cy - rh / 2],
                [cx + rw / 2, cy - rh / 2],
                [cx + rw / 2, cy + rh / 2],
                [cx - rw / 2, cy + rh / 2],
            ],
            dtype=np.float32,
        ) + jitter

        patch_w, patch_h = max(32, int(rw)), max(32, int(rh))
        # Whiteboard / light panel / dark monitor / window glass
        style = int(rng.integers(0, 4))
        if style == 0:  # Whiteboard with dark aluminum border
            fill = tuple(int(v) for v in rng.integers(215, 252, size=3))
            border = tuple(int(v) for v in rng.integers(15, 70, size=3))
        elif style == 1:  # Monitor / TV screen with bezel
            fill = tuple(int(v) for v in rng.integers(25, 95, size=3))
            border = tuple(int(v) for v in rng.integers(5, 35, size=3))
        elif style == 2:  # Window with mullions
            fill = tuple(int(v) for v in rng.integers(160, 235, size=3))
            border = tuple(int(v) for v in rng.integers(40, 120, size=3))
        else:  # Poster / framed picture
            fill = tuple(int(v) for v in rng.integers(100, 240, size=3))
            border = tuple(int(v) for v in rng.integers(10, 90, size=3))

        patch = np.full((patch_h, patch_w, 3), fill, dtype=np.uint8)
        bw_px = max(3, int(rng.uniform(0.02, 0.07) * min(patch_w, patch_h)))
        cv2.rectangle(patch, (0, 0), (patch_w - 1, patch_h - 1), border, bw_px)

        # Optionally draw window mullions or text-like lines, NEVER a centered backboard-like inner shooter's box
        if style == 2:
            cv2.line(patch, (patch_w // 2, 0), (patch_w // 2, patch_h), border, max(2, bw_px // 2))
            cv2.line(patch, (0, patch_h // 2), (patch_w, patch_h // 2), border, max(2, bw_px // 2))
        elif style == 0 and rng.random() < 0.5:
            # Horizontal writing lines on a whiteboard
            for frac in (0.25, 0.45, 0.65):
                y_ln = int(patch_h * frac)
                cv2.line(patch, (int(patch_w * 0.1), y_ln), (int(patch_w * 0.85), y_ln), (120, 120, 120), 2)

        M = cv2.getPerspectiveTransform(
            np.array([[0, 0], [patch_w - 1, 0], [patch_w - 1, patch_h - 1], [0, patch_h - 1]], np.float32),
            dst,
        )
        warped = cv2.warpPerspective(patch, M, (w, h))
        mask = cv2.warpPerspective(np.full((patch_h, patch_w), 255, np.uint8), M, (w, h))
        img = np.where(mask[..., None] > 127, warped, img)

    # Mild sensor noise + slight blur for realism
    noise = rng.normal(0.0, float(rng.uniform(2.0, 9.0)), size=img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.4:
        img = cv2.GaussianBlur(img, (3, 3), 0.7)
    return img


def _make_indoor_robust_variant(
    im: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create a realistic indoor / low-contrast / non-orange-rim appearance variant."""
    out = cv2.resize(im, (896, 504), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    # Desaturate / shift rim hue so the model does not over-rely on bright orange rims or blue sky
    hsv = cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    sat_scale = float(rng.uniform(0.15, 0.65))
    val_scale = float(rng.uniform(0.55, 0.95))
    hsv[..., 1] = np.clip(hsv[..., 1] * sat_scale, 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * val_scale, 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

    # Mild indoor fluorescent glare / uneven illumination gradient
    h, w = out.shape[:2]
    gx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    gy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    cx, cy = float(rng.uniform(-0.6, 0.6)), float(rng.uniform(-0.6, 0.6))
    glare = np.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / float(rng.uniform(0.25, 0.9)))
    out = np.clip(out + glare[..., None] * float(rng.uniform(10.0, 35.0)), 0, 255).astype(np.uint8)

    # Mild webcam sensor noise / motion blur
    if rng.random() < 0.5:
        out = cv2.GaussianBlur(out, (3, 3), float(rng.uniform(0.5, 1.1)))
    noise = rng.normal(0.0, float(rng.uniform(2.0, 6.0)), size=out.shape)
    return np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def convert_dataset(
    src_dir: Path,
    dst_dir: Path,
    offset_ratio: float = DEFAULT_OFFSET_RATIO,
    unrotate_train: bool = True,
    dedup_train: bool = True,
    aspect_aug: bool = True,
    bg_dir: Path | None = None,
    max_bg: int = 40,
    hard_negatives: int = 10,
    seed: int = 42,
) -> None:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)

    rng = np.random.default_rng(seed)
    stats: dict[str, dict[str, int]] = {}

    for split in ("train", "valid", "test"):
        split_img_dir = src_dir / split / "images"
        if not split_img_dir.exists():
            continue
        src_imgs = sorted(glob.glob(str(split_img_dir / "*")))
        out_img_dir = dst_dir / split / "images"
        out_lbl_dir = dst_dir / split / "labels"
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        rot_map = detect_train_rotations(src_imgs) if (split == "train" and unrotate_train) else {}

        # Deduplicate Roboflow 2x sibling copies in train, preferring upright (unrotated) sibling
        selected_imgs = src_imgs
        if split == "train" and dedup_train:
            by_prefix: dict[str, list[str]] = {}
            for p in src_imgs:
                prefix = Path(p).name.split(".rf.")[0]
                by_prefix.setdefault(prefix, []).append(p)
            deduped: list[str] = []
            for prefix, paths in by_prefix.items():
                upright = [p for p in paths if p not in rot_map]
                deduped.append(upright[0] if upright else paths[0])
            selected_imgs = deduped

        n_images = 0
        n_objs = 0
        n_unrot = 0
        n_neg = 0

        for img_path in selected_imgs:
            stem = Path(img_path).stem
            lbl_path = str(src_dir / split / "labels" / f"{stem}.txt")
            objs = load_polygons(lbl_path)

            im = cv2.imread(img_path)
            if im is None:
                raise RuntimeError(f"Failed to read image: {img_path}")

            rot = rot_map.get(img_path)
            if rot == "CW":
                im = cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE)
                objs = [(c, rot_ccw_pts(pts)) for c, pts in objs]
                n_unrot += 1
            elif rot == "CCW":
                im = cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)
                objs = [(c, rot_cw_pts(pts)) for c, pts in objs]
                n_unrot += 1

            ordered_objs = [(cls_id, polygon_to_ordered_quad(pts)) for cls_id, pts in objs]

            # 1. Base upright sample
            n_objs += _write_sample(out_img_dir, out_lbl_dir, stem, im, ordered_objs, offset_ratio)
            n_images += 1

            # 2. Train-only realistic 16:9 aspect-ratio, multi-scale & indoor-lighting variants
            if split == "train" and aspect_aug and ordered_objs:
                wide_im = cv2.resize(im, (896, 504), interpolation=cv2.INTER_LINEAR)
                n_objs += _write_sample(
                    out_img_dir, out_lbl_dir, f"{stem}__wide169", wide_im, ordered_objs, offset_ratio
                )
                n_images += 1

                zoom_im, zoom_objs = _make_zoomed_169_variant(im, ordered_objs, rng)
                n_objs += _write_sample(
                    out_img_dir, out_lbl_dir, f"{stem}__zoom169", zoom_im, zoom_objs, offset_ratio
                )
                n_images += 1

                indoor_im = _make_indoor_robust_variant(im, rng)
                n_objs += _write_sample(
                    out_img_dir, out_lbl_dir, f"{stem}__indoor169", indoor_im, ordered_objs, offset_ratio
                )
                n_images += 1

        # 3. Real background negative images + synthetic hard-negative rectangular distractors
        if split == "train":
            if bg_dir is not None and bg_dir.exists():
                bg_imgs = sorted(
                    p for p in bg_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
                )
                for idx, bg_p in enumerate(bg_imgs[: max(0, max_bg)]):
                    bg_im = cv2.imread(str(bg_p))
                    if bg_im is None:
                        continue
                    out_name = f"bg_{idx:04d}_{bg_p.stem}"
                    cv2.imwrite(str(out_img_dir / f"{out_name}.jpg"), bg_im, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    (out_lbl_dir / f"{out_name}.txt").write_text("", encoding="utf-8")
                    n_images += 1
                    n_neg += 1

            for idx in range(max(0, hard_negatives)):
                hn_im = _generate_hard_negative_rect(rng, idx)
                out_name = f"hardneg_{idx:04d}"
                cv2.imwrite(str(out_img_dir / f"{out_name}.jpg"), hn_im, [cv2.IMWRITE_JPEG_QUALITY, 92])
                (out_lbl_dir / f"{out_name}.txt").write_text("", encoding="utf-8")
                n_images += 1
                n_neg += 1

        stats[split] = {
            "images": n_images,
            "objects": n_objs,
            "negatives": n_neg,
            "unrotated": n_unrot,
        }

    data_yaml = {
        "path": str(dst_dir.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 1,
        "names": {0: "backboard"},
        "kpt_shape": [5, 3],
        "kpt_oks_sigmas": DEFAULT_KPT_OKS_SIGMAS,
        "flip_idx": [1, 0, 3, 2, 4],
        "keypoint_names": ["top_left", "top_right", "bottom_right", "bottom_left", "hoop_target"],
        "hoop_offset_ratio": offset_ratio,
    }
    with open(dst_dir / "data.yaml", "w", encoding="utf-8") as fp:
        yaml.safe_dump(data_yaml, fp, sort_keys=False, allow_unicode=True)

    print("[rimsight-prepare-hoop] Conversion complete!")
    for split, info in stats.items():
        print(
            f"  {split:5s}: {info['images']} images ({info['negatives']} negatives), "
            f"{info['objects']} backboards, {info['unrotated']} unrotated"
        )
    print(f"  data.yaml: {dst_dir / 'data.yaml'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare YOLO26-Pose hoop recognition dataset.")
    parser.add_argument(
        "--src",
        type=Path,
        default=Path("Backboard-Segmentation.v1i.yolo26"),
        help="Source Roboflow segmentation dataset directory",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=Path("datasets/hoop_pose"),
        help="Output YOLO26-Pose dataset directory",
    )
    parser.add_argument(
        "--offset-ratio",
        type=float,
        default=DEFAULT_OFFSET_RATIO,
        help="Upward offset ratio from bottom center toward top center (default: 0.20)",
    )
    parser.add_argument(
        "--no-unrotate",
        action="store_true",
        help="Disable un-rotating the 90-degree rotated training copies",
    )
    parser.add_argument(
        "--no-dedup",
        action="store_true",
        help="Keep duplicate Roboflow sibling copies in train",
    )
    parser.add_argument(
        "--no-aspect-aug",
        action="store_true",
        help="Disable 16:9 landscape & zoomed-out positive variants",
    )
    parser.add_argument(
        "--bg-dir",
        type=Path,
        default=None,
        help="Optional directory of real background/negative images (no hoops) to add with empty labels",
    )
    parser.add_argument(
        "--max-bg",
        type=int,
        default=40,
        help="Maximum real background negative images to include from --bg-dir (default: 40)",
    )
    parser.add_argument(
        "--hard-negatives",
        type=int,
        default=10,
        help="Number of synthetic rectangular distractor negative images to generate (default: 10)",
    )
    args = parser.parse_args()
    convert_dataset(
        args.src,
        args.dst,
        args.offset_ratio,
        unrotate_train=not args.no_unrotate,
        dedup_train=not args.no_dedup,
        aspect_aug=not args.no_aspect_aug,
        bg_dir=args.bg_dir,
        max_bg=args.max_bg,
        hard_negatives=args.hard_negatives,
    )


if __name__ == "__main__":
    main()
