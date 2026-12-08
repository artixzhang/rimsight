"""Convert Roboflow Backboard-Segmentation polygon dataset into a YOLO26-Pose dataset."""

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

from .detector import DEFAULT_OFFSET_RATIO, compute_hoop_from_corners

# Indices (in sorted train/images order) verified as 90-deg rotated Roboflow augmentation copies
# in Backboard-Segmentation.v1i.yolo26; each is paired with an upright sibling of the same source.
ROTATED_TRAIN_INDICES = {
    1, 3, 5, 23, 25, 27, 30, 33, 34, 38, 41, 43, 45, 46, 48, 54, 57, 59, 61, 62,
    66, 74, 78, 81, 83, 85, 86, 89, 94, 97, 98, 101, 102, 104, 107, 108, 111,
    114, 118, 121, 123,
}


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


def convert_dataset(
    src_dir: Path,
    dst_dir: Path,
    offset_ratio: float = DEFAULT_OFFSET_RATIO,
    unrotate_train: bool = True,
) -> None:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)

    stats = {}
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
        n_objs = 0
        n_unrot = 0

        for img_path in src_imgs:
            stem = Path(img_path).stem
            ext = Path(img_path).suffix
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

            out_img_path = out_img_dir / f"{stem}{ext}"
            if rot is not None:
                cv2.imwrite(str(out_img_path), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            else:
                shutil.copy2(img_path, out_img_path)

            lines = []
            for cls_id, pts in objs:
                quad = polygon_to_ordered_quad(pts)
                hoop_pt = np.clip(compute_hoop_from_corners(quad, offset_ratio=offset_ratio), 0.0, 1.0)
                lines.append(format_pose_line(cls_id, quad, hoop_pt))
                n_objs += 1

            with open(out_lbl_dir / f"{stem}.txt", "w", encoding="utf-8") as fp:
                fp.write("\n".join(lines) + ("\n" if lines else ""))

        stats[split] = {"images": len(src_imgs), "objects": n_objs, "unrotated": n_unrot}

    data_yaml = {
        "path": str(dst_dir.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 1,
        "names": {0: "backboard"},
        "kpt_shape": [5, 3],
        "flip_idx": [1, 0, 3, 2, 4],
        "keypoint_names": ["top_left", "top_right", "bottom_right", "bottom_left", "hoop_target"],
        "hoop_offset_ratio": offset_ratio,
    }
    with open(dst_dir / "data.yaml", "w", encoding="utf-8") as fp:
        yaml.safe_dump(data_yaml, fp, sort_keys=False, allow_unicode=True)

    print("[rimsight-prepare] Conversion complete!")
    for split, info in stats.items():
        print(
            f"  {split:5s}: {info['images']} images, {info['objects']} backboards, "
            f"{info['unrotated']} unrotated"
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
    args = parser.parse_args()
    convert_dataset(args.src, args.dst, args.offset_ratio, unrotate_train=not args.no_unrotate)


if __name__ == "__main__":
    main()
