#!/usr/bin/env python3
"""
kitti_to_yolo.py — Convert KITTI 2D labels to YOLO format.

Usage (folders):
  python kitti_to_yolo.py \
    --images_dir datasets/kitti-like/images/train \
    --kitti_dir  datasets/kitti-like/kitti_labels/train \
    --yolo_dir   datasets/kitti-like/labels/train \
    --classes "Car,Pedestrian,Cyclist,palletjack,baseball" \
    --allow_missing_labels \
    --recursive \
    --write_data_yaml datasets/kitti-like/data.yaml \
    --dataset_root datasets/kitti-like

Notes:
- KITTI line format: type, trunc, occ, alpha, xmin, ymin, xmax, ymax, h, w, l, x, y, z, ry
- This script uses only `type` and 2D bbox (xmin..ymax).
- Unknown classes are skipped unless you list them in --classes.
"""
import os
import sys
import glob
import argparse
from pathlib import Path
from typing import List, Tuple, Optional

try:
    from PIL import Image
except ImportError:
    raise SystemExit("Please install Pillow:  pip install Pillow")

def parse_args():
    ap = argparse.ArgumentParser("KITTI → YOLO converter")
    ap.add_argument("--images_dir", required=True, type=str, help="Directory with images")
    ap.add_argument("--kitti_dir",  required=True, type=str, help="Directory with KITTI .txt labels")
    ap.add_argument("--yolo_dir",   required=True, type=str, help="Output directory for YOLO .txt labels")
    ap.add_argument("--classes",    required=True, type=str,
                    help="Comma-separated class names in the desired YOLO index order (e.g., 'Car,Pedestrian,Cyclist')")
    ap.add_argument("--exts", default=".png,.jpg,.jpeg,.bmp", type=str, help="Image extensions to include")
    ap.add_argument("--recursive", action="store_true", help="Recurse into subfolders of images_dir")
    ap.add_argument("--allow_missing_labels", action="store_true",
                    help="If no KITTI label exists for an image, write an empty YOLO file")
    ap.add_argument("--max_truncation", type=float, default=None,
                    help="Skip objects with truncation > this value (KITTI field 2). None = keep all.")
    ap.add_argument("--max_occlusion", type=int, default=None,
                    help="Skip objects with occlusion > this value (KITTI field 3). 0..3; None = keep all.")
    ap.add_argument("--min_box_wh", type=int, default=1,
                    help="Skip boxes whose clipped width or height < this many pixels")
    ap.add_argument("--write_data_yaml", type=str, default=None,
                    help="If set, write a YOLO data.yaml here (needs --dataset_root)")
    ap.add_argument("--dataset_root", type=str, default=None,
                    help="Root path for data.yaml (path:, train:, val: are relative to this).")
    return ap.parse_args()

def list_images(root: str, exts: Tuple[str, ...], recursive: bool) -> List[Path]:
    pattern = "**/*" if recursive else "*"
    files = [Path(p) for p in glob.glob(str(Path(root) / pattern), recursive=recursive)]
    return [p for p in files if p.suffix.lower() in exts]

def read_kitti_lines(label_path: Path) -> List[str]:
    with open(label_path, "r") as f:
        return [ln.strip() for ln in f.read().splitlines() if ln.strip()]

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def kitti_line_to_yolo(
    line: str,
    w: int, h: int,
    class_to_id: dict,
    max_truncation: Optional[float],
    max_occlusion: Optional[int],
    min_wh: int
) -> Optional[str]:
    # KITTI: type, trunc, occ, alpha, xmin, ymin, xmax, ymax, ...
    f = line.split()
    if len(f) < 8:
        return None

    cls = f[0]
    if cls.lower() == "dontcare":
        return None

    # Filters
    try:
        trunc = float(f[1])
        occ   = int(float(f[2]))  # some writers store as float; cast to int safely
    except Exception:
        trunc, occ = 0.0, 0

    if max_truncation is not None and trunc > max_truncation:
        return None
    if max_occlusion is not None and occ > max_occlusion:
        return None

    # Parse bbox
    try:
        xmin, ymin, xmax, ymax = map(float, f[4:8])
    except Exception:
        return None

    # Clip to image bounds
    xmin = clamp(int(round(xmin)), 0, w - 1)
    ymin = clamp(int(round(ymin)), 0, h - 1)
    xmax = clamp(int(round(xmax)), 0, w - 1)
    ymax = clamp(int(round(ymax)), 0, h - 1)

    if xmax <= xmin or ymax <= ymin:
        return None

    bw = xmax - xmin
    bh = ymax - ymin
    if bw < min_wh or bh < min_wh:
        return None

    if cls not in class_to_id:
        # Unknown class → skip (user controls via --classes)
        return None

    cid = class_to_id[cls]
    cx = (xmin + xmax) / 2.0 / w
    cy = (ymin + ymax) / 2.0 / h
    ww = bw / w
    hh = bh / h

    return f"{cid} {cx:.6f} {cy:.6f} {ww:.6f} {hh:.6f}"

def write_data_yaml(path: Path, dataset_root: Path, classes: List[str]):
    # Minimal YOLO data.yaml writer
    # Leaves train/val as relative subpaths; edit as needed.
    content = [
        f"path: {dataset_root.as_posix()}",
        "train: images/train",
        "val: images/val",
        "names:"
    ]
    for i, name in enumerate(classes):
        content.append(f"  {i}: {name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(content) + "\n", encoding="utf-8")

def main():
    args = parse_args()

    exts = tuple(e.strip().lower() if e.strip().startswith(".") else "." + e.strip().lower()
                 for e in args.exts.split(","))
    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    if not classes:
        raise SystemExit("ERROR: --classes cannot be empty.")
    class_to_id = {c: i for i, c in enumerate(classes)}

    images = list_images(args.images_dir, exts, args.recursive)
    if not images:
        raise SystemExit(f"ERROR: No images found in {args.images_dir} with exts {exts}")

    yolo_dir = Path(args.yolo_dir)
    yolo_dir.mkdir(parents=True, exist_ok=True)

    kitti_dir = Path(args.kitti_dir)

    total_imgs = 0
    total_boxes = 0
    skipped_unknown = 0
    missing_labels = 0

    for img_path in images:
        total_imgs += 1
        stem = img_path.stem
        label_path = kitti_dir / f"{stem}.txt"

        try:
            with Image.open(img_path) as img:
                w, h = img.size
        except Exception as e:
            print(f"[WARN] Could not open image {img_path}: {e}")
            continue

        out_txt = yolo_dir / f"{stem}.txt"
        lines_out: List[str] = []

        if not label_path.exists():
            if args.allow_missing_labels:
                out_txt.write_text("", encoding="utf-8")
                missing_labels += 1
                continue
            else:
                print(f"[WARN] Missing label for {img_path.name} ({label_path})")
                missing_labels += 1
                continue

        for ln in read_kitti_lines(label_path):
            y = kitti_line_to_yolo(
                ln, w, h, class_to_id,
                args.max_truncation, args.max_occlusion, args.min_box_wh
            )
            if y is None:
                # If it's unknown class, count it for logging
                tok0 = ln.split()[0] if ln.split() else ""
                if tok0 and tok0 not in class_to_id and tok0.lower() != "dontcare":
                    skipped_unknown += 1
                continue
            lines_out.append(y)

        out_txt.write_text("\n".join(lines_out) + ("\n" if lines_out else ""), encoding="utf-8")
        total_boxes += len(lines_out)

    print(f"[DONE] Images processed: {total_imgs}")
    print(f"[DONE] YOLO labels written to: {yolo_dir}")
    print(f"[STATS] Total YOLO boxes: {total_boxes}")
    if missing_labels:
        print(f"[STATS] Images with missing/empty labels: {missing_labels}")
    if skipped_unknown:
        print(f"[STATS] Objects skipped due to unknown class: {skipped_unknown}")

    if args.write_data_yaml:
        if not args.dataset_root:
            print("[WARN] --write_data_yaml set but --dataset_root not provided; skipping YAML.")
        else:
            write_data_yaml(Path(args.write_data_yaml), Path(args.dataset_root), classes)
            print(f"[DONE] Wrote data.yaml → {args.write_data_yaml}")

if __name__ == "__main__":
    main()
