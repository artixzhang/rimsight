"""Prepare a clean, deduplicated, multi-source YOLO26 basketball detection dataset.

Fuses:
- Basketball.v1i.yolo26.zip (diverse courts, airborne shots, varied ball colors; drops 'rim')
- basketball.v2i.yolo26.zip (indoor lab close/medium range + hand occlusions; un-stretched to 4:3)
- Basketball.v5i.yolo26.zip (deduplicated by prefix; adds 640px courts + real empty court negatives)
- Real COCO non-ball backgrounds (--bg-dir) + synthetic orange/round hard-negative distractors
  (hard hats / domes / ceiling lamps / round signs) to prevent false positives in lab environments.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np
import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _parse_yolo_boxes(raw_text: str, keep_classes: set[int]) -> list[tuple[float, float, float, float]]:
    boxes: list[tuple[float, float, float, float]] = []
    for line in raw_text.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        if cls_id not in keep_classes:
            continue
        xc, yc, bw, bh = map(float, parts[1:5])
        if bw <= 1e-4 or bh <= 1e-4:
            continue
        xc = float(np.clip(xc, 0.0, 1.0))
        yc = float(np.clip(yc, 0.0, 1.0))
        bw = float(np.clip(bw, 1e-4, 1.0))
        bh = float(np.clip(bh, 1e-4, 1.0))
        boxes.append((xc, yc, bw, bh))
    return boxes


def _format_boxes(boxes: list[tuple[float, float, float, float]]) -> str:
    return "\n".join(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for xc, yc, bw, bh in boxes) + (
        "\n" if boxes else ""
    )


def _image_dhash(im: np.ndarray) -> str:
    """Fast 8x8 perceptual dHash to prevent duplicate images leaking across train/val/test."""
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):016x}"


def _generate_round_distractor(rng: np.random.Generator, idx: int) -> np.ndarray:
    """Generate indoor/lab hard negatives containing orange/round non-basketball objects.

    Specifically targets safety helmets/domes, ceiling LED spotlights, orange bowls/spheres
    without basketball seams, clocks, and signage so the detector learns basketball texture
    and rib patterns rather than firing on any orange blob.
    """
    w, h = (854, 480) if idx % 2 == 0 else (640, 480)
    bg0 = rng.integers(80, 225, size=3).astype(np.float32)
    bg1 = np.clip(bg0 + rng.integers(-40, 40, size=3), 30, 245).astype(np.float32)
    gx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
    gy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    img = np.clip(bg0 * (1.0 - 0.5 * (gx + gy)) + bg1 * (0.5 * (gx + gy)), 0, 255).astype(np.uint8)

    # Optional lab table / floor horizontal divider
    if rng.random() < 0.7:
        table_y = int(h * rng.uniform(0.55, 0.80))
        table_col = tuple(int(v) for v in rng.integers(140, 220, size=3))
        cv2.rectangle(img, (0, table_y), (w, h), table_col, -1)

    n_objs = int(rng.integers(1, 5))
    for _ in range(n_objs):
        kind = int(rng.integers(0, 4))
        cx = int(rng.uniform(0.12, 0.88) * w)
        cy = int(rng.uniform(0.15, 0.85) * h)
        r = int(rng.uniform(0.04, 0.16) * min(w, h))

        if kind == 0:
            # Orange/yellow safety helmet dome (half-ellipse + brim, smooth plastic sheen)
            col = (
                int(rng.integers(0, 45)),
                int(rng.integers(100, 185)),
                int(rng.integers(210, 255)),
            )
            cv2.ellipse(img, (cx, cy), (r, int(r * 0.82)), 0, 180, 360, col, -1, cv2.LINE_AA)
            cv2.ellipse(img, (cx, cy), (int(r * 1.18), max(4, int(r * 0.18))), 0, 0, 360, col, -1, cv2.LINE_AA)
            # Glossy plastic highlight
            hl = tuple(min(255, c + 65) for c in col)
            cv2.ellipse(
                img,
                (cx - r // 4, cy - r // 3),
                (max(3, r // 3), max(2, r // 6)),
                -25,
                0,
                360,
                hl,
                -1,
                cv2.LINE_AA,
            )
        elif kind == 1:
            # Smooth orange/brown/red circle/sphere (no basketball rib pattern)
            col = (
                int(rng.integers(10, 70)),
                int(rng.integers(80, 165)),
                int(rng.integers(180, 255)),
            )
            cv2.circle(img, (cx, cy), r, col, -1, cv2.LINE_AA)
            hl = tuple(min(255, c + 55) for c in col)
            cv2.circle(img, (cx - r // 4, cy - r // 4), max(2, r // 3), hl, -1, cv2.LINE_AA)
        elif kind == 2:
            # Ceiling round spotlight / mocap IR ring camera
            ring_col = (
                int(rng.integers(180, 255)),
                int(rng.integers(140, 240)),
                int(rng.integers(180, 255)),
            )
            cv2.circle(img, (cx, cy), r, (30, 30, 35), -1, cv2.LINE_AA)
            cv2.circle(img, (cx, cy), max(3, int(r * 0.72)), ring_col, max(2, r // 5), cv2.LINE_AA)
        else:
            # Round wall clock / sign with border
            cv2.circle(img, (cx, cy), r, (240, 240, 240), -1, cv2.LINE_AA)
            cv2.circle(img, (cx, cy), r, (40, 40, 40), max(2, r // 10), cv2.LINE_AA)
            cv2.line(img, (cx, cy), (cx + r // 2, cy - r // 3), (30, 30, 30), 2, cv2.LINE_AA)
            cv2.line(img, (cx, cy), (cx - r // 3, cy - r // 2), (30, 30, 30), 2, cv2.LINE_AA)

    noise = rng.normal(0.0, float(rng.uniform(2.0, 7.0)), size=img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.4:
        img = cv2.GaussianBlur(img, (3, 3), 0.7)
    return img


def _is_interior_landscape_squashed(boxes: list[tuple[float, float, float, float]]) -> bool:
    """Detect clearly unoccluded interior basketballs squashed horizontally by Roboflow Stretch."""
    if len(boxes) != 1:
        return False
    xc, yc, bw, bh = boxes[0]
    if bw < 0.04 or bh < 0.04:
        return False
    # Ensure box is away from image edges (not clipped/occluded by border)
    if (xc - bw / 2) < 0.03 or (xc + bw / 2) > 0.97 or (yc - bh / 2) < 0.03 or (yc + bh / 2) > 0.97:
        return False
    ratio = bw / bh
    return 0.52 <= ratio <= 0.78


def _rotate_boxes_90(
    boxes: list[tuple[float, float, float, float]], direction: str
) -> list[tuple[float, float, float, float]]:
    """Rotate normalized YOLO (xc, yc, bw, bh) boxes by 90 deg CW or CCW."""
    out: list[tuple[float, float, float, float]] = []
    for xc, yc, bw, bh in boxes:
        if direction == "cw":
            out.append((1.0 - yc, xc, bh, bw))
        else:
            out.append((yc, 1.0 - xc, bh, bw))
    return out


def prepare_ball_dataset(
    src_dir: Path,
    dst_dir: Path,
    *,
    bg_dir: Path | None = None,
    max_bg: int = 65,
    extra_neg_dirs: list[Path] | None = None,
    max_extra_neg: int = 1200,
    extra_pos_dirs: list[Path] | None = None,
    extra_pos_repeat: int = 2,
    extra_pos_rot90: bool = False,
    hard_negatives: int = 25,
    seed: int = 42,
) -> None:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)

    for split in ("train", "valid", "test"):
        (dst_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (dst_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    seen_hashes: set[str] = set()
    stats = {sp: {"images": 0, "boxes": 0, "negatives": 0, "skipped_dup": 0} for sp in ("train", "valid", "test")}

    def save_entry(
        split: str,
        name: str,
        im: np.ndarray,
        boxes: list[tuple[float, float, float, float]],
        *,
        dedup_hash: bool = True,
    ) -> bool:
        if dedup_hash:
            dh = _image_dhash(im)
            if dh in seen_hashes:
                stats[split]["skipped_dup"] += 1
                return False
            seen_hashes.add(dh)

        cv2.imwrite(str(dst_dir / split / "images" / f"{name}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 93])
        (dst_dir / split / "labels" / f"{name}.txt").write_text(_format_boxes(boxes), encoding="utf-8")
        stats[split]["images"] += 1
        stats[split]["boxes"] += len(boxes)
        if not boxes:
            stats[split]["negatives"] += 1
        return True

    # Source specs: (zip_name, prefix_tag, keep_classes, force_size_wh, dedup_by_prefix, include_splits)
    # Process valid/test FIRST so perceptual hash dedup guarantees zero val/test leakage into train!
    sources = [
        ("basketball.v2i.yolo26.zip", "v2lab", {0}, (640, 480), False, ("valid", "train")),
        ("Basketball.v1i.yolo26.zip", "v1ee", {0, 2}, None, False, ("valid", "test", "train")),
        ("Basketball.v5i.yolo26.zip", "v5phys", {0}, None, True, ("train",)),
    ]

    for target_split in ("valid", "test", "train"):
        for zip_name, tag, keep_cls, force_wh, dedup_prefix, allowed_splits in sources:
            if target_split not in allowed_splits:
                continue
            zpath = src_dir / zip_name
            if not zpath.exists():
                print(f"[rimsight-prepare-ball] Warning: missing {zpath}, skipping.")
                continue

            with zipfile.ZipFile(zpath) as zf:
                all_names = set(zf.namelist())
                img_entries = sorted(
                    n for n in all_names if n.startswith(f"{target_split}/images/") and not n.endswith("/")
                )

                if dedup_prefix:
                    by_pref: dict[str, str] = {}
                    for n in img_entries:
                        pref = Path(n).name.split(".rf.")[0]
                        by_pref.setdefault(pref, n)
                    img_entries = sorted(by_pref.values())

                for idx, im_name in enumerate(img_entries):
                    raw = zf.read(im_name)
                    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                    if im is None:
                        continue

                    lbl_name = im_name.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
                    raw_lbl = zf.read(lbl_name).decode("utf-8", errors="replace") if lbl_name in all_names else ""
                    boxes = _parse_yolo_boxes(raw_lbl, keep_cls)

                    # In v1, skip images that ONLY had 'rim' (class 1) so we don't accidentally treat unannotated balls or rims weirdly;
                    # keep genuinely empty background frames!
                    if tag == "v1ee" and not boxes and raw_lbl.strip():
                        continue

                    if force_wh is not None:
                        im = cv2.resize(im, force_wh, interpolation=cv2.INTER_LINEAR)
                    elif target_split == "train" and _is_interior_landscape_squashed(boxes):
                        # Restore natural landscape circle ratio (~4:3 or 16:9) so circles aren't ovals!
                        ratio = boxes[0][2] / boxes[0][3]
                        scale_x = float(np.clip(1.0 / ratio, 1.15, 1.75))
                        new_w = int(round(im.shape[1] * scale_x))
                        new_h = im.shape[0]
                        im = cv2.resize(im, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

                    out_stem = f"{tag}_{idx:04d}_{hashlib.md5(im_name.encode()).hexdigest()[:6]}"
                    save_entry(target_split, out_stem, im, boxes, dedup_hash=True)

    # Add real COCO non-ball background negatives to train
    if bg_dir is not None and bg_dir.exists():
        bg_imgs = sorted(
            p for p in bg_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        for idx, bg_p in enumerate(bg_imgs[: max(0, max_bg)]):
            bg_im = cv2.imread(str(bg_p))
            if bg_im is None:
                continue
            save_entry("train", f"bg_coco_{idx:04d}", bg_im, [], dedup_hash=True)

    # Add curated real-world hard-negative directories (e.g., mined COCO person/chair/orange/clock/sign scenes)
    if extra_neg_dirs:
        extra_added = 0
        for d_idx, neg_dir in enumerate(extra_neg_dirs):
            if not neg_dir.exists():
                print(f"[rimsight-prepare-ball] Warning: missing extra neg dir {neg_dir}, skipping.")
                continue
            neg_imgs = sorted(
                p for p in neg_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            )
            for idx, np_path in enumerate(neg_imgs):
                if extra_added >= max(0, max_extra_neg):
                    break
                im = cv2.imread(str(np_path))
                if im is None:
                    continue
                if save_entry("train", f"hardneg_real_{d_idx}_{idx:04d}_{np_path.stem[:16]}", im, [], dedup_hash=True):
                    extra_added += 1

    # Add manually annotated real-world positive datasets (e.g. robot end-effector occluded balls)
    if extra_pos_dirs:
        pos_added = 0
        rep = max(1, int(extra_pos_repeat))
        for d_idx, pos_dir in enumerate(extra_pos_dirs):
            img_sub = pos_dir / "images" if (pos_dir / "images").is_dir() else pos_dir
            lbl_sub = pos_dir / "labels" if (pos_dir / "labels").is_dir() else pos_dir
            if not img_sub.exists():
                print(f"[rimsight-prepare-ball] Warning: missing extra pos dir {pos_dir}, skipping.")
                continue
            pos_imgs = sorted(
                p for p in img_sub.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            )
            for idx, im_p in enumerate(pos_imgs):
                lbl_p = lbl_sub / f"{im_p.stem}.txt"
                if not lbl_p.exists():
                    continue
                im = cv2.imread(str(im_p))
                if im is None:
                    continue
                boxes = _parse_yolo_boxes(lbl_p.read_text(encoding="utf-8", errors="replace"), {0})
                variants: list[tuple[str, np.ndarray, list[tuple[float, float, float, float]]]] = [
                    ("orig", im, boxes)
                ]
                if extra_pos_rot90:
                    variants.append(
                        ("cw90", cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE), _rotate_boxes_90(boxes, "cw"))
                    )
                    variants.append(
                        ("ccw90", cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE), _rotate_boxes_90(boxes, "ccw"))
                    )
                for vtag, vim, vboxes in variants:
                    for r_i in range(rep):
                        stem = f"realpos_{d_idx}_{idx:04d}_{im_p.stem[:18]}_{vtag}_r{r_i}"
                        if save_entry("train", stem, vim, vboxes, dedup_hash=False):
                            pos_added += 1
        print(f"[rimsight-prepare-ball] Added {pos_added} real-world domain positive samples to train.")

    # Add synthetic orange/round hard-negative distractors (safety helmets, lamps, smooth balls)
    for idx in range(max(0, hard_negatives)):
        hn_im = _generate_round_distractor(rng, idx)
        save_entry("train", f"hardneg_round_{idx:04d}", hn_im, [], dedup_hash=False)

    data_yaml = {
        "path": str(dst_dir.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 1,
        "names": {0: "basketball"},
    }
    with open(dst_dir / "data.yaml", "w", encoding="utf-8") as fp:
        yaml.safe_dump(data_yaml, fp, sort_keys=False, allow_unicode=True)

    print("[rimsight-prepare-ball] Preparation complete!")
    for sp in ("train", "valid", "test"):
        s = stats[sp]
        neg_pct = 100.0 * s["negatives"] / max(1, s["images"])
        print(
            f"  {sp:5s}: {s['images']:4d} images ({s['negatives']:3d} negatives = {neg_pct:4.1f}%), "
            f"{s['boxes']:4d} basketballs, {s['skipped_dup']:3d} dups skipped"
        )
    print(f"  data.yaml: {dst_dir / 'data.yaml'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare merged YOLO26 basketball detection dataset.")
    parser.add_argument("--src-dir", type=Path, default=Path("datasets/basketball"))
    parser.add_argument("--dst", type=Path, default=Path("datasets/ball_det"))
    parser.add_argument("--bg-dir", type=Path, default=Path("datasets/bg_train"))
    parser.add_argument("--max-bg", type=int, default=65)
    parser.add_argument(
        "--extra-neg-dir",
        type=Path,
        action="append",
        default=[],
        help="Additional directory of real-world non-basketball hard negatives (repeatable)",
    )
    parser.add_argument("--max-extra-neg", type=int, default=1200)
    parser.add_argument(
        "--extra-pos-dir",
        type=Path,
        action="append",
        default=[],
        help="Additional labeled YOLO directory (images/ + labels/) of domain positives (repeatable)",
    )
    parser.add_argument("--extra-pos-repeat", type=int, default=2)
    parser.add_argument(
        "--extra-pos-rot90",
        action="store_true",
        help="Also add 90-deg CW & CCW rotated copies (great for converting portrait phone shots to landscape)",
    )
    parser.add_argument("--hard-negatives", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    prepare_ball_dataset(
        args.src_dir,
        args.dst,
        bg_dir=args.bg_dir if args.bg_dir.exists() else None,
        max_bg=args.max_bg,
        extra_neg_dirs=args.extra_neg_dir or None,
        max_extra_neg=args.max_extra_neg,
        extra_pos_dirs=args.extra_pos_dir or None,
        extra_pos_repeat=args.extra_pos_repeat,
        extra_pos_rot90=args.extra_pos_rot90,
        hard_negatives=args.hard_negatives,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
