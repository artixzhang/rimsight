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
import json
import os
import re
import shutil
import zipfile
from collections import defaultdict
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


def _base_rf_stem(name: str) -> str:
    return re.sub(r"\.rf\.[0-9a-f]+(\.\w+)?$", "", Path(name).name)


def _robocon_video_group(stem: str) -> str:
    s = stem.lstrip("-")
    # Group by YouTube/game title prefix before frame index
    s = re.split(r"[_-]\d{3,}|_mp4|_jpg|_png|_\d{1,2}$", s)[0]
    return s[:36] or "misc"


def _format_pose_line_partial(
    cls_id: int,
    bbox_xywh: tuple[float, float, float, float],
    kpts5: list[tuple[float, float, int]],
) -> str:
    xc, yc, bw, bh = bbox_xywh
    vals = [str(cls_id), f"{xc:.6f}", f"{yc:.6f}", f"{max(bw, 1e-4):.6f}", f"{max(bh, 1e-4):.6f}"]
    for x, y, v in kpts5:
        if v <= 0:
            vals.extend(["0.000000", "0.000000", "0"])
        else:
            vals.extend([f"{float(np.clip(x, 0.0, 1.0)):.6f}", f"{float(np.clip(y, 0.0, 1.0)):.6f}", "2"])
    return " ".join(vals)


def _write_raw_sample(
    out_img_dir: Path,
    out_lbl_dir: Path,
    name: str,
    im: np.ndarray,
    lines: list[str],
    jpeg_quality: int = 93,
) -> int:
    cv2.imwrite(str(out_img_dir / f"{name}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    with open(out_lbl_dir / f"{name}.txt", "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


def _parse_kpt_lines(
    lbl_txt: str,
    offset_ratio: float,
    allow_partial: bool = True,
) -> tuple[list[str], list[np.ndarray], bool]:
    """Parse YOLO pose label text (4 or 10 kpts) into canonical 5-kpt lines.

    Returns (lines, complete_quads, drop_image).
    """
    lines: list[str] = []
    complete_quads: list[np.ndarray] = []
    if not lbl_txt.strip():
        return lines, complete_quads, False

    raw_lines = [ln.strip() for ln in lbl_txt.strip().splitlines() if ln.strip()]
    for ln in raw_lines:
        toks = [float(x) for x in ln.split()]
        if len(toks) < 17:
            continue
        cls_id = 0
        xc, yc, bw, bh = toks[1], toks[2], toks[3], toks[4]
        raw_pts = np.array([[toks[5 + 3 * k], toks[5 + 3 * k + 1]] for k in range(4)], dtype=np.float64)
        raw_vis = [int(round(toks[5 + 3 * k + 2])) for k in range(4)]
        n_vis = sum(1 for v in raw_vis if v > 0)

        if n_vis == 4:
            quad = polygon_to_ordered_quad(raw_pts)
            w_span = float(quad[:, 0].max() - quad[:, 0].min())
            h_span = float(quad[:, 1].max() - quad[:, 1].min())
            if w_span < 0.008 or h_span < 0.008:
                continue
            hoop_pt = np.clip(compute_hoop_from_corners(quad, offset_ratio=offset_ratio), 0.0, 1.0)
            lines.append(format_pose_line(cls_id, quad, hoop_pt))
            complete_quads.append(quad)
        elif allow_partial and n_vis >= 2:
            # Preserve Robocon canonical [TL, TR, BR, BL] slot alignment for partially visible backboards
            kpts5 = [
                (float(raw_pts[k, 0]), float(raw_pts[k, 1]), 2 if raw_vis[k] > 0 else 0)
                for k in range(4)
            ]
            kpts5.append((0.0, 0.0, 0))
            x1 = float(np.clip(xc - bw * 0.5, 0.0, 1.0))
            y1 = float(np.clip(yc - bh * 0.5, 0.0, 1.0))
            x2 = float(np.clip(xc + bw * 0.5, 0.0, 1.0))
            y2 = float(np.clip(yc + bh * 0.5, 0.0, 1.0))
            lines.append(
                _format_pose_line_partial(
                    cls_id,
                    (0.5 * (x1 + x2), 0.5 * (y1 + y2), max(x2 - x1, 1e-4), max(y2 - y1, 1e-4)),
                    kpts5,
                )
            )
        else:
            # Single-corner fragment: drop image if it would otherwise become a fake empty negative
            if len(raw_lines) == 1:
                return [], [], True
    if raw_lines and not lines:
        return [], [], True
    return lines, complete_quads, False


def _make_indoor_robust_inplace(
    im: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply realistic indoor / low-saturation / non-orange-rim / fluorescent-glare transform preserving size."""
    out = im.astype(np.float32)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.float32)
    # Strongly desaturate or shift hue so the detector never relies on bright orange rims
    if rng.random() < 0.7:
        hsv[..., 1] = np.clip(hsv[..., 1] * float(rng.uniform(0.05, 0.45)), 0, 255)
    else:
        hsv[..., 0] = (hsv[..., 0] + float(rng.uniform(35.0, 145.0))) % 180.0
        hsv[..., 1] = np.clip(hsv[..., 1] * float(rng.uniform(0.30, 0.85)), 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * float(rng.uniform(0.55, 1.05)), 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

    # Fluorescent ceiling reflection / uneven illumination gradient
    h, w = out.shape[:2]
    gx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    gy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    cx, cy = float(rng.uniform(-0.6, 0.6)), float(rng.uniform(-0.6, 0.6))
    glare = np.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / float(rng.uniform(0.18, 0.8)))
    out = np.clip(out + glare[..., None] * float(rng.uniform(15.0, 48.0)), 0, 255).astype(np.uint8)

    if rng.random() < 0.45:
        out = cv2.GaussianBlur(out, (3, 3), float(rng.uniform(0.4, 1.0)))
    noise = rng.normal(0.0, float(rng.uniform(2.0, 6.0)), size=out.shape)
    return np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _make_closeup_crop(
    im: np.ndarray,
    quads: list[np.ndarray],
    rng: np.random.Generator,
    out_w: int = 800,
    out_h: int = 600,
    target_frac_range: tuple[float, float] = (0.28, 0.58),
) -> tuple[np.ndarray, list[np.ndarray]] | None:
    """Create a robot-range close-up crop around a backboard (removes distant gym-floor bias)."""
    if not quads:
        return None
    h, w = im.shape[:2]
    q0 = quads[int(rng.integers(0, len(quads)))]
    qcx = float(q0[:, 0].mean()) * w
    qcy = float(q0[:, 1].mean()) * h
    qw = float(q0[:, 0].max() - q0[:, 0].min()) * w
    qh = float(q0[:, 1].max() - q0[:, 1].min()) * h
    if qw < 22.0 or qh < 14.0:
        return None

    target_frac = float(rng.uniform(*target_frac_range))
    crop_w = int(np.clip(qw / target_frac, max(qw * 1.45, 120.0), w * 0.88))
    crop_h = int(round(crop_w * out_h / out_w))
    if crop_h > h:
        crop_h = h
        crop_w = int(round(crop_h * out_w / out_h))
    if crop_w < 96 or crop_h < 72:
        return None

    margin_x = max(10.0, qw * 0.16)
    margin_y = max(10.0, qh * 0.16)
    min_x = max(0.0, q0[:, 0].max() * w + margin_x - crop_w)
    max_x = min(float(w - crop_w), q0[:, 0].min() * w - margin_x)
    min_y = max(0.0, q0[:, 1].max() * h + margin_y - crop_h)
    max_y = min(float(h - crop_h), q0[:, 1].min() * h - margin_y)
    if max_x < min_x or max_y < min_y:
        x0 = int(np.clip(qcx - crop_w * 0.5, 0, w - crop_w))
        y0 = int(np.clip(qcy - crop_h * 0.5, 0, h - crop_h))
    else:
        x0 = int(rng.uniform(min_x, max_x))
        y0 = int(rng.uniform(min_y, max_y))

    crop = im[y0 : y0 + crop_h, x0 : x0 + crop_w]
    resized = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

    new_quads: list[np.ndarray] = []
    for q in quads:
        nq = q.copy()
        nq[:, 0] = (q[:, 0] * w - x0) / float(crop_w)
        nq[:, 1] = (q[:, 1] * h - y0) / float(crop_h)
        if (nq[:, 0] >= -0.02).all() and (nq[:, 0] <= 1.02).all() and (nq[:, 1] >= -0.02).all() and (nq[:, 1] <= 1.02).all():
            nq_c = np.clip(nq, 0.0, 1.0)
            if (nq_c[:, 0].max() - nq_c[:, 0].min()) > 0.04:
                new_quads.append(nq_c)
    if not new_quads:
        return None
    return resized, new_quads


def _make_oblique_perspective_variant(
    im: np.ndarray,
    quads: list[np.ndarray],
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[np.ndarray]] | None:
    """Apply realistic 3D yaw/tilt homography to simulate strong oblique side viewing angles."""
    if not quads:
        return None
    h, w = im.shape[:2]
    # Simulate yaw perspective foreshortening (left or right edge compressed + vertical tilt)
    sign = 1.0 if rng.random() < 0.5 else -1.0
    dx_in = float(rng.uniform(0.08, 0.22)) * w
    dy_in = float(rng.uniform(0.06, 0.18)) * h
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    if sign > 0:
        dst = np.array(
            [[0, 0], [w - 1 - dx_in, dy_in], [w - 1 - dx_in, h - 1 - dy_in], [0, h - 1]],
            dtype=np.float32,
        )
    else:
        dst = np.array(
            [[dx_in, dy_in], [w - 1, 0], [w - 1, h - 1], [dx_in, h - 1 - dy_in]],
            dtype=np.float32,
        )
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(im, H, (w, h), borderMode=cv2.BORDER_REFLECT_101)

    new_quads: list[np.ndarray] = []
    for q in quads:
        pts_px = (q * np.array([w, h], dtype=np.float64)).astype(np.float32).reshape(-1, 1, 2)
        t_px = cv2.perspectiveTransform(pts_px, H).reshape(-1, 2)
        t_norm = t_px / np.array([w, h], dtype=np.float32)
        if (t_norm[:, 0] >= 0.0).all() and (t_norm[:, 0] <= 1.0).all() and (t_norm[:, 1] >= 0.0).all() and (t_norm[:, 1] <= 1.0).all():
            new_quads.append(polygon_to_ordered_quad(t_norm.astype(np.float64)))
    if not new_quads:
        return None
    return warped, new_quads


def _make_portrait_916_crop(
    im: np.ndarray,
    quads: list[np.ndarray],
    rng: np.random.Generator,
    out_w: int = 540,
    out_h: int = 960,
) -> tuple[np.ndarray, list[np.ndarray]] | None:
    """Create a realistic 9:16 portrait crop/pad around a backboard from a landscape frame."""
    if not quads:
        return None
    h, w = im.shape[:2]
    q0 = quads[0]
    qcx = float(q0[:, 0].mean()) * w
    qw = float(q0[:, 0].max() - q0[:, 0].min()) * w
    # Crop horizontally around the backboard to ~9:16 proportion, padding top/bottom smoothly if needed
    crop_w = int(np.clip(max(qw * float(rng.uniform(1.55, 2.55)), h * 0.5625), 220, w))
    crop_h = int(round(crop_w * out_h / out_w))
    x0 = int(np.clip(qcx - crop_w * float(rng.uniform(0.38, 0.62)), 0, w - crop_w))
    strip = im[:, x0 : x0 + crop_w]
    sh, sw = strip.shape[:2]
    if crop_h > sh:
        pad_total = crop_h - sh
        pad_top = int(round(pad_total * float(rng.uniform(0.25, 0.70))))
        pad_bot = pad_total - pad_top
        padded = cv2.copyMakeBorder(strip, pad_top, pad_bot, 0, 0, cv2.BORDER_REFLECT_101)
        blurred = cv2.GaussianBlur(padded, (0, 0), sigmaX=12.0, sigmaY=12.0)
        mask = np.zeros((crop_h, sw), dtype=np.float32)
        mask[pad_top : pad_top + sh, :] = 1.0
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=4.0, sigmaY=4.0)[..., None]
        canvas = np.clip(padded * mask + blurred * (1.0 - mask), 0, 255).astype(np.uint8)
        y_off = -pad_top
    else:
        qcy = float(q0[:, 1].mean()) * h
        y_off = int(np.clip(qcy - crop_h * 0.5, 0, sh - crop_h))
        canvas = strip[y_off : y_off + crop_h, :]

    resized = cv2.resize(canvas, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    new_quads: list[np.ndarray] = []
    for q in quads:
        nq = q.copy()
        nq[:, 0] = (q[:, 0] * w - x0) / float(sw)
        nq[:, 1] = (q[:, 1] * h - y_off) / float(crop_h)
        if (nq[:, 0] >= -0.01).all() and (nq[:, 0] <= 1.01).all() and (nq[:, 1] >= -0.01).all() and (nq[:, 1] <= 1.01).all():
            new_quads.append(polygon_to_ordered_quad(np.clip(nq, 0.0, 1.0)))
    if not new_quads:
        return None
    return resized, new_quads


def _make_aspect_safe_zoom_out(
    im: np.ndarray,
    quads: list[np.ndarray],
    rng: np.random.Generator,
    scale_range: tuple[float, float] = (0.48, 0.78),
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Zoom out an image while preserving its EXACT 1:1 pixel aspect ratio (zero stretch distortion)."""
    h, w = im.shape[:2]
    scale = float(rng.uniform(*scale_range))
    pw = max(64, int(round(w * scale)))
    ph = max(64, int(round(h * scale)))
    resized = cv2.resize(im, (pw, ph), interpolation=cv2.INTER_AREA)
    ox = int(rng.integers(8, max(9, w - pw - 7)))
    oy = int(rng.integers(8, max(9, h - ph - 7)))

    padded = cv2.copyMakeBorder(resized, oy, h - ph - oy, ox, w - pw - ox, cv2.BORDER_REFLECT_101)
    blurred_bg = cv2.GaussianBlur(padded, (0, 0), sigmaX=16.0, sigmaY=16.0)
    mask = np.zeros((h, w), dtype=np.float32)
    mask[oy : oy + ph, ox : ox + pw] = 1.0
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=4.0, sigmaY=4.0)[..., None]
    blended = np.clip(padded.astype(np.float32) * mask + blurred_bg.astype(np.float32) * (1.0 - mask), 0, 255).astype(np.uint8)

    new_quads: list[np.ndarray] = []
    for q in quads:
        nq = q.copy()
        nq[:, 0] = (ox + q[:, 0] * pw) / float(w)
        nq[:, 1] = (oy + q[:, 1] * ph) / float(h)
        new_quads.append(polygon_to_ordered_quad(np.clip(nq, 0.0, 1.0)))
    return blended, new_quads


def _make_zoomed_crop_169(
    im: np.ndarray,
    quads: list[np.ndarray],
    rng: np.random.Generator,
    out_w: int = 960,
    out_h: int = 540,
) -> tuple[np.ndarray, list[np.ndarray]] | None:
    """Create a 16:9 zoomed crop around a distant backboard (e.g. 4K CCTV view)."""
    return _make_closeup_crop(im, quads, rng, out_w=out_w, out_h=out_h, target_frac_range=(0.20, 0.48))


def _assign_video_groups(
    group_counts: dict[str, int],
    val_ratio: float = 0.12,
    test_ratio: float = 0.11,
    seed: int = 42,
) -> dict[str, str]:
    """Deterministically assign entire video groups to train/valid/test (zero frame leakage)."""
    total = sum(group_counts.values())
    target_val = int(round(total * val_ratio))
    target_test = int(round(total * test_ratio))

    # Keep the largest 2 groups in train so train has broad coverage; distribute medium/small groups
    ordered = sorted(group_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    assign: dict[str, str] = {}
    val_n = 0
    test_n = 0

    for idx, (g, cnt) in enumerate(ordered):
        if idx < 2:
            assign[g] = "train"
            continue
        # Alternate filling val and test with medium-sized groups without overshooting wildly
        if val_n < target_val and (val_n + cnt <= target_val * 1.25 or val_n == 0):
            assign[g] = "valid"
            val_n += cnt
        elif test_n < target_test and (test_n + cnt <= target_test * 1.25 or test_n == 0):
            assign[g] = "test"
            test_n += cnt
        else:
            assign[g] = "train"
    return assign


def build_multi_source_dataset(
    backboard_root: Path,
    dst_dir: Path,
    bg_dir: Path | None = None,
    offset_ratio: float = DEFAULT_OFFSET_RATIO,
    seed: int = 42,
) -> None:
    """Fuse all multi-source backboard zips + real negatives into a clean canonical 5-kpt dataset."""
    if dst_dir.exists():
        shutil.rmtree(dst_dir)

    rng = np.random.default_rng(seed)
    dirs: dict[str, tuple[Path, Path]] = {}
    stats: dict[str, dict[str, int]] = {}
    for split in ("train", "valid", "test"):
        im_d = dst_dir / split / "images"
        lb_d = dst_dir / split / "labels"
        im_d.mkdir(parents=True, exist_ok=True)
        lb_d.mkdir(parents=True, exist_ok=True)
        dirs[split] = (im_d, lb_d)
        stats[split] = {"images": 0, "objects": 0, "negatives": 0}

    def add_sample(split: str, name: str, im: np.ndarray, lines: list[str]) -> None:
        im_d, lb_d = dirs[split]
        n_obj = _write_raw_sample(im_d, lb_d, name, im, lines)
        stats[split]["images"] += 1
        stats[split]["objects"] += n_obj
        if n_obj == 0:
            stats[split]["negatives"] += 1

    def _quads_to_lines(qs: list[np.ndarray]) -> list[str]:
        return [
            format_pose_line(
                0,
                q,
                np.clip(compute_hoop_from_corners(q, offset_ratio=offset_ratio), 0.0, 1.0),
            )
            for q in qs
        ]

    # 1. Robocon v5: keep ALL crisp transparent-glass frames at natural 16:9 (960x540), grouped by video
    # (Avoid blurry upscaled crops or synthetic perspective warps which degrade outdoor glass top-edge accuracy!)
    z_robo = backboard_root / "robocon-dataset-nonlimitation" / "backboard_dataset.v5i.yolov8.zip"
    if z_robo.exists():
        print(f"[multi-hoop] Processing Robocon v5 (full crisp 16:9): {z_robo}")
        with zipfile.ZipFile(z_robo) as zf:
            names = set(zf.namelist())
            entries = []
            grp_counts: dict[str, int] = defaultdict(int)
            for n in sorted(names):
                if "/images/" not in n or n.endswith("/"):
                    continue
                st = _base_rf_stem(n)
                grp = _robocon_video_group(st)
                grp_counts[grp] += 1
                entries.append((n, st, grp))
            grp_split = _assign_video_groups(grp_counts, val_ratio=0.12, test_ratio=0.11, seed=seed)

            for idx, (n, st, grp) in enumerate(entries):
                lbl = n.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
                lbl_txt = zf.read(lbl).decode("utf-8", errors="ignore") if lbl in names else ""
                lines, _, drop = _parse_kpt_lines(lbl_txt, offset_ratio, allow_partial=True)
                if drop:
                    continue
                im = cv2.imdecode(np.frombuffer(zf.read(n), np.uint8), cv2.IMREAD_COLOR)
                if im is None:
                    continue
                im_169 = cv2.resize(im, (960, 540), interpolation=cv2.INTER_LINEAR)
                add_sample(grp_split[grp], f"robo_{idx:04d}", im_169, lines)

    # 2. personal-octpp (183 unique stems, crisp native 640x480 4:3, zero synthetic warp)
    z_oct = backboard_root / "personal-octpp" / "Basketball backboard keypoint.v2i.yolov8.zip"
    if z_oct.exists():
        print(f"[multi-hoop] Processing personal-octpp: {z_oct}")
        with zipfile.ZipFile(z_oct) as zf:
            names = set(zf.namelist())
            by_stem: dict[str, list[str]] = defaultdict(list)
            for n in sorted(names):
                if "/images/" in n and not n.endswith("/"):
                    by_stem[_base_rf_stem(n)].append(n)
            v4_idx = 0
            for idx, (st, cand_paths) in enumerate(sorted(by_stem.items())):
                best_im = None
                best_n = None
                best_sat = -1.0
                for n in cand_paths:
                    im = cv2.imdecode(np.frombuffer(zf.read(n), np.uint8), cv2.IMREAD_COLOR)
                    if im is None:
                        continue
                    sat = float(cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[..., 1].mean())
                    if sat > best_sat:
                        best_sat = sat
                        best_im = im
                        best_n = n
                if best_im is None or best_n is None:
                    continue
                lbl = best_n.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
                lbl_txt = zf.read(lbl).decode("utf-8", errors="ignore") if lbl in names else ""
                lines, _, drop = _parse_kpt_lines(lbl_txt, offset_ratio, allow_partial=False)
                if drop or not lines:
                    continue
                if st.startswith("video4_"):
                    sp = "valid" if (v4_idx % 2 == 0) else "test"
                    v4_idx += 1
                    add_sample(sp, f"octpp_{idx:04d}", best_im, lines)
                else:
                    add_sample("train", f"octpp_{idx:04d}", best_im, lines)

    # 3. basketball-vdxue (native 4K 16:9 -> crisp 1280x720 + crisp zoomed 16:9 crops directly from 4K!)
    z_vdx = backboard_root / "basketball-vdxue" / "backboard-1.v4i.yolov8.zip"
    if z_vdx.exists():
        print(f"[multi-hoop] Processing basketball-vdxue: {z_vdx}")
        with zipfile.ZipFile(z_vdx) as zf:
            names = set(zf.namelist())
            by_cam: dict[str, dict[str, str]] = defaultdict(dict)
            for n in sorted(names):
                if "/images/" in n and not n.endswith("/"):
                    st = _base_rf_stem(n)
                    cam = st.split("_mp4")[0] if "_mp4" in st else "other"
                    by_cam[cam].setdefault(st, n)

            out_idx = 0
            for cam, stem_map in sorted(by_cam.items()):
                items = sorted(stem_map.items())
                target_n = min(40, len(items))
                picks = [items[int(i)] for i in np.linspace(0, len(items) - 1, target_n)]
                for local_i, (st, n) in enumerate(picks):
                    lbl = n.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
                    lbl_txt = zf.read(lbl).decode("utf-8", errors="ignore") if lbl in names else ""
                    lines, quads, drop = _parse_kpt_lines(lbl_txt, offset_ratio, allow_partial=False)
                    if drop or not lines:
                        continue
                    im = cv2.imdecode(np.frombuffer(zf.read(n), np.uint8), cv2.IMREAD_COLOR)
                    if im is None:
                        continue
                    im_720 = cv2.resize(im, (1280, 720), interpolation=cv2.INTER_AREA)
                    if local_i < 5:
                        sp = "valid"
                    elif local_i < 10:
                        sp = "test"
                    else:
                        sp = "train"
                    add_sample(sp, f"vdx_{out_idx:04d}", im_720, lines)
                    if sp == "train" and quads:
                        # Crop directly from crisp 4K source so zoomed glass edges stay razor-sharp!
                        zoomed = _make_zoomed_crop_169(im, quads, rng, out_w=960, out_h=540)
                        if zoomed is not None:
                            z_im, z_quads = zoomed
                            add_sample("train", f"vdx_{out_idx:04d}_zoom", z_im, _quads_to_lines(z_quads))
                    out_idx += 1

    # 4. Original Backboard-Segmentation.v1i.yolo26.zip (clean 16:9 + lighting variant, zero aspect warp)
    z_seg = backboard_root / "Backboard-Segmentation.v1i.yolo26.zip"
    if z_seg.exists():
        print(f"[multi-hoop] Processing Backboard-Segmentation: {z_seg}")
        tmp_seg = dst_dir / "_tmp_seg_extract"
        with zipfile.ZipFile(z_seg) as zf:
            zf.extractall(tmp_seg)
        try:
            seg_idx = 0
            for split in ("train", "valid", "test"):
                sp_img_dir = tmp_seg / split / "images"
                if not sp_img_dir.exists():
                    continue
                src_imgs = sorted(glob.glob(str(sp_img_dir / "*")))
                rot_map = detect_train_rotations(src_imgs) if split == "train" else {}
                selected = src_imgs
                if split == "train":
                    by_pref: dict[str, list[str]] = defaultdict(list)
                    for p in src_imgs:
                        by_pref[Path(p).name.split(".rf.")[0]].append(p)
                    selected = [
                        ([p for p in ps if p not in rot_map] or ps)[0]
                        for ps in by_pref.values()
                    ]
                for img_path in selected:
                    stem = Path(img_path).stem
                    lbl_path = str(tmp_seg / split / "labels" / f"{stem}.txt")
                    objs = load_polygons(lbl_path)
                    im = cv2.imread(img_path)
                    if im is None or not objs:
                        continue
                    rot = rot_map.get(img_path)
                    if rot == "CW":
                        im = cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE)
                        objs = [(c, rot_ccw_pts(pts)) for c, pts in objs]
                    elif rot == "CCW":
                        im = cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)
                        objs = [(c, rot_cw_pts(pts)) for c, pts in objs]
                    quads = [polygon_to_ordered_quad(pts) for _, pts in objs]
                    lines = _quads_to_lines(quads)
                    im_169 = cv2.resize(im, (960, 540), interpolation=cv2.INTER_LINEAR)
                    add_sample(split, f"seg_{seg_idx:04d}", im_169, lines)
                    if split == "train":
                        add_sample("train", f"seg_{seg_idx:04d}_indoor", _make_indoor_robust_inplace(im_169, rng), lines)
                    seg_idx += 1
        finally:
            shutil.rmtree(tmp_seg, ignore_errors=True)

    # 4b. Manually verified custom indoor backboard frames (100% aspect-faithful, zero synthetic warp!)
    slai_dir = backboard_root / "SLAI_labeled"
    slai_ann = slai_dir / "annotations.json"
    if slai_ann.exists():
        recs = json.loads(slai_ann.read_text(encoding="utf-8"))
        usable = [r for r in recs if not r.get("excluded") and len(r.get("corners_xy") or []) == 4]
        print(f"[multi-hoop] Processing SLAI_labeled manual annotations: {len(usable)} verified frames (aspect-faithful 5x)")
        for idx, rec in enumerate(usable):
            im_p = slai_dir / "images" / f"{rec['stem']}.jpg"
            im = cv2.imread(str(im_p))
            if im is None:
                continue
            h, w = im.shape[:2]
            q_px = np.array(rec["corners_xy"], dtype=np.float64)
            q_norm = polygon_to_ordered_quad(np.clip(q_px / np.array([w, h], dtype=np.float64), 0.0, 1.0))
            quads = [q_norm]
            lines = _quads_to_lines(quads)

            # 1) Clean original 1280x720
            add_sample("train", f"slai_{idx:03d}_orig", im, lines)

            # 2) Clean portrait 9:16 crop (exact 1:1 pixel aspect ratio)
            p916 = _make_portrait_916_crop(im, quads, rng)
            if p916 is not None:
                add_sample("train", f"slai_{idx:03d}_p916", p916[0], _quads_to_lines(p916[1]))

            # 3) Clean aspect-preserving zoomed-out 1280x720 (exact 1:1 pixel aspect ratio)
            far_im, far_qs = _make_aspect_safe_zoom_out(im, quads, rng, scale_range=(0.48, 0.78))
            add_sample("train", f"slai_{idx:03d}_far", far_im, _quads_to_lines(far_qs))

            # 4) Clean crisp 16:9 close-up crop (exact 16:9 pixel aspect ratio)
            cc = _make_closeup_crop(im, quads, rng, out_w=960, out_h=540, target_frac_range=(0.35, 0.60))
            if cc is not None:
                add_sample("train", f"slai_{idx:03d}_close", cc[0], _quads_to_lines(cc[1]))

            # 5) Lighting/glare robustness on exact original geometry
            add_sample("train", f"slai_{idx:03d}_light", _make_indoor_robust_inplace(im, rng), lines)

    # 5. Clean real non-hoop background negatives (indoor/outdoor COCO scenes)
    if bg_dir is not None and bg_dir.exists():
        bg_imgs = sorted(p for p in bg_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        print(f"[multi-hoop] Adding {len(bg_imgs)} real negative backgrounds from {bg_dir}")
        n_bg = len(bg_imgs)
        n_val_bg = min(20, max(1, int(n_bg * 0.15)))
        n_test_bg = min(20, max(1, int(n_bg * 0.15)))
        for idx, bg_p in enumerate(bg_imgs):
            im = cv2.imread(str(bg_p))
            if im is None:
                continue
            if idx < n_val_bg:
                sp = "valid"
            elif idx < n_val_bg + n_test_bg:
                sp = "test"
            else:
                sp = "train"
            add_sample(sp, f"bg_{idx:04d}", im, [])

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

    print("\n[rimsight-prepare-hoop] Multi-source dataset build complete!")
    for split, info in stats.items():
        print(
            f"  {split:5s}: {info['images']:4d} images "
            f"({info['negatives']:3d} negatives), {info['objects']:4d} backboards"
        )
    print(f"  data.yaml: {dst_dir / 'data.yaml'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare YOLO26-Pose hoop recognition dataset.")
    parser.add_argument(
        "--multi-root",
        type=Path,
        default=None,
        help="Multi-source backboard dataset root (e.g. datasets/backboard) to fuse all zips",
    )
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
    if args.multi_root is not None:
        build_multi_source_dataset(
            args.multi_root,
            args.dst,
            bg_dir=args.bg_dir,
            offset_ratio=args.offset_ratio,
        )
        return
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
