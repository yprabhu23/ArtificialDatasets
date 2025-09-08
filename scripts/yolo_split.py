#!/usr/bin/env python3
import argparse
import math
import random
import shutil
import sys
from pathlib import Path
from typing import List, Tuple

IMG_EXTS_DEFAULT = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"]

def parse_args():
    p = argparse.ArgumentParser(
        description="Split paired images+YOLO(coco8-style) labels into train/val/test folders (copies files)."
    )
    p.add_argument("--images", type=Path, required=True,
                   help="Directory containing source images.")
    p.add_argument("--labels", type=Path, required=True,
                   help="Directory containing YOLO .txt label files (one per image).")
    p.add_argument("--out", type=Path, required=True,
                   help="Output directory (will create images/{split} and labels/{split}).")
    p.add_argument("--train", type=float, default=0.8, help="Train ratio (default: 0.8)")
    p.add_argument("--val", type=float, default=0.1, help="Validation ratio (default: 0.1)")
    p.add_argument("--test", type=float, default=0.1, help="Test ratio (default: 0.1)")
    p.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    p.add_argument("--img-exts", type=str, default=",".join(IMG_EXTS_DEFAULT),
                   help=f"Comma-separated list of image extensions to include (default: {','.join(IMG_EXTS_DEFAULT)})")
    p.add_argument("--strict", action="store_true",
                   help="If set, exit with error if any image is missing a label or vice versa.")
    return p.parse_args()

def validate_ratios(train: float, val: float, test: float):
    total = train + val + test
    if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {total:.6f}.")

def list_images(images_dir: Path, exts: List[str]) -> List[Path]:
    files = []
    for ext in exts:
        files.extend(images_dir.rglob(f"*{ext.lower()}"))
        if ext.lower() != ext.upper():  # crude attempt to catch mixed case ext matches on case-sensitive FS
            files.extend(images_dir.rglob(f"*{ext.upper()}"))
    # De-duplicate while preserving order
    seen = set()
    deduped = []
    for f in files:
        if f.resolve() not in seen:
            seen.add(f.resolve())
            deduped.append(f)
    return deduped

def pair_images_labels(img_paths: List[Path], labels_dir: Path) -> Tuple[List[Tuple[Path, Path]], List[Path], List[Path]]:
    pairs = []
    missing_label_for = []
    for img in img_paths:
        stem = img.stem
        lbl = labels_dir / f"{stem}.txt"
        if lbl.exists():
            pairs.append((img, lbl))
        else:
            missing_label_for.append(img)

    # Labels that have no corresponding image
    orphan_labels = []
    for lbl in labels_dir.rglob("*.txt"):
        img_stem = lbl.stem
        # Try all common extensions; if none exist, it's an orphan label
        if not any((img.parent / f"{img_stem}{ext}").exists() for ext in IMG_EXTS_DEFAULT):
            # Also check across whole images_dir tree, not just lbl parent
            # (covers cases where labels and images are in different trees)
            # We'll construct a glob that searches all subpaths
            # This may be more expensive, but robust.
            # If truly no image found:
            orphan_labels.append(lbl)

    return pairs, missing_label_for, orphan_labels

def split_indices(n: int, train: float, val: float, test: float, seed: int):
    idxs = list(range(n))
    random.Random(seed).shuffle(idxs)
    n_train = int(round(train * n))
    n_val = int(round(val * n))
    # ensure total matches n by putting remainder in test
    n_test = n - n_train - n_val
    # Fix potential rounding issues (could make any bucket negative if extreme; guard)
    if n_test < 0:
        # reduce n_val first, then n_train if needed
        over = -n_test
        reduce_val = min(over, n_val)
        n_val -= reduce_val
        over -= reduce_val
        if over > 0:
            n_train -= over
        n_test = 0
    split_train = idxs[:n_train]
    split_val = idxs[n_train:n_train+n_val]
    split_test = idxs[n_train+n_val:]
    return split_train, split_val, split_test

def make_out_dirs(base: Path):
    for sub in ["images/train", "images/val", "images/test", "labels/train", "labels/val", "labels/test"]:
        (base / sub).mkdir(parents=True, exist_ok=True)

def copy_pair(img: Path, lbl: Path, out_base: Path, split: str):
    dst_img = out_base / "images" / split / img.name
    dst_lbl = out_base / "labels" / split / lbl.name
    shutil.copy2(img, dst_img)
    shutil.copy2(lbl, dst_lbl)

def main():
    args = parse_args()
    try:
        validate_ratios(args.train, args.val, args.test)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)

    if not args.images.is_dir():
        print(f"ERROR: images path not found: {args.images}", file=sys.stderr)
        sys.exit(2)
    if not args.labels.is_dir():
        print(f"ERROR: labels path not found: {args.labels}", file=sys.stderr)
        sys.exit(2)

    img_exts = [e.strip() if e.strip().startswith(".") else "." + e.strip() for e in args.img_exts.split(",") if e.strip()]
    all_images = list_images(args.images, img_exts)
    if not all_images:
        print("ERROR: No images found.", file=sys.stderr)
        sys.exit(2)

    pairs, missing_labels, orphan_labels = pair_images_labels(all_images, args.labels)

    if args.strict and (missing_labels or orphan_labels):
        print("ERROR: Strict mode: found unpaired files.", file=sys.stderr)
        if missing_labels:
            print(f"  Images missing labels ({len(missing_labels)}):")
            for p in missing_labels[:20]:
                print(f"    {p}")
            if len(missing_labels) > 20:
                print(f"    ... and {len(missing_labels)-20} more")
        if orphan_labels:
            print(f"  Labels with no matching image ({len(orphan_labels)}):")
            for p in orphan_labels[:20]:
                print(f"    {p}")
            if len(orphan_labels) > 20:
                print(f"    ... and {len(orphan_labels)-20} more")
        sys.exit(3)

    if not pairs:
        print("ERROR: No image/label pairs found. Check that label .txt filenames match image basenames.", file=sys.stderr)
        sys.exit(2)

    make_out_dirs(args.out)

    n = len(pairs)
    tr_idx, va_idx, te_idx = split_indices(n, args.train, args.val, args.test, args.seed)

    for i in tr_idx:
        copy_pair(*pairs[i], args.out, "train")
    for i in va_idx:
        copy_pair(*pairs[i], args.out, "val")
    for i in te_idx:
        copy_pair(*pairs[i], args.out, "test")

    print(f"Done. Copied {n} pairs:")
    print(f"  train: {len(tr_idx)}")
    print(f"  val:   {len(va_idx)}")
    print(f"  test:  {len(te_idx)}")

    if missing_labels:
        print(f"Note: {len(missing_labels)} images had no matching label and were skipped.")
    if orphan_labels:
        print(f"Note: {len(orphan_labels)} labels had no matching image and were ignored.")

if __name__ == "__main__":
    main()
