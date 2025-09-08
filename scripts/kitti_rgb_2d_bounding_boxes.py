# draw_kitti_boxes.py
import os, glob, argparse
import cv2

def parse_kitti_line(line):
    """
    KITTI 2D label format (15 fields):
    type, trunc, occ, alpha, xmin, ymin, xmax, ymax, h, w, l, x, y, z, ry
    We only need: type, xmin..ymax.
    """
    f = line.strip().split()
    if len(f) < 8:
        return None
    cls = f[0]
    if cls.lower() == "dontcare":
        return None
    try:
        xmin, ymin, xmax, ymax = map(float, f[4:8])
    except Exception:
        return None
    return cls, int(round(xmin)), int(round(ymin)), int(round(xmax)), int(round(ymax))

def draw_boxes_on_image(img_path, label_path, out_dir, thickness=2):
    img = cv2.imread(img_path)
    if img is None:
        print(f"[WARN] Could not read image: {img_path}")
        return
    h, w = img.shape[:2]

    if not os.path.exists(label_path):
        print(f"[INFO] No label found for {os.path.basename(img_path)} (creating image copy).")
        os.makedirs(out_dir, exist_ok=True)
        cv2.imwrite(os.path.join(out_dir, os.path.basename(img_path)), img)
        return

    with open(label_path, "r") as f:
        lines = f.read().strip().splitlines()

    n = 0
    for line in lines:
        parsed = parse_kitti_line(line)
        if not parsed: 
            continue
        cls, xmin, ymin, xmax, ymax = parsed

        # clip to image bounds
        xmin = max(0, min(w - 1, xmin))
        xmax = max(0, min(w - 1, xmax))
        ymin = max(0, min(h - 1, ymin))
        ymax = max(0, min(h - 1, ymax))

        # skip invalid/empty boxes
        if xmax <= xmin or ymax <= ymin:
            continue

        # choose a color deterministically by class name
        color = tuple(int(v) for v in (
            (hash(cls) >> 0) & 255,
            (hash(cls) >> 8) & 255,
            (hash(cls) >> 16) & 255,
        ))
        cv2.rectangle(img, (xmin, ymin), (xmax, ymax), color, thickness)
        cv2.putText(img, cls, (xmin, max(0, ymin - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        n += 1

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, os.path.basename(img_path))
    cv2.imwrite(out_path, img)
    print(f"[OK] {os.path.basename(img_path)}: drew {n} boxes -> {out_path}")

def main():
    ap = argparse.ArgumentParser(description="Draw KITTI 2D bounding boxes for verification.")
    ap.add_argument("--image", type=str, help="Path to a single image file.")
    ap.add_argument("--label", type=str, help="Path to the corresponding KITTI label file.")
    ap.add_argument("--images_dir", type=str, help="Path to images directory.")
    ap.add_argument("--labels_dir", type=str, help="Path to labels directory.")
    ap.add_argument("--out_dir", type=str, default="out_vis", help="Output folder for visualizations.")
    ap.add_argument("--exts", type=str, default=".png,.jpg,.jpeg", help="Image extensions, comma-separated.")
    args = ap.parse_args()

    if args.image and args.label:
        draw_boxes_on_image(args.image, args.label, args.out_dir)
        return

    if args.images_dir and args.labels_dir:
        exts = tuple(e.strip().lower() for e in args.exts.split(","))
        img_paths = [p for p in glob.glob(os.path.join(args.images_dir, "*")) if p.lower().endswith(exts)]
        if not img_paths:
            print("[ERR] No images found. Check --images_dir and --exts.")
            return
        for ip in sorted(img_paths):
            base = os.path.splitext(os.path.basename(ip))[0]
            lp = os.path.join(args.labels_dir, base + ".txt")
            draw_boxes_on_image(ip, lp, args.out_dir)
        return

    print("[ERR] Provide either --image + --label OR --images_dir + --labels_dir")

if __name__ == "__main__":
    main()
