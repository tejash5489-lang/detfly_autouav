"""
Convert the raw Det-Fly download into the COCO layout D-FINE reads, with one
fixed, reproducible split.

    python scripts/prepare_detfly.py --src /path/to/DetFly_raw --out data/detfly

Input: the two folders from the Det-Fly download (any nesting is fine):
    <src>/.../*.jpg   images (3840x2160)
    <src>/.../*.xml   Pascal VOC annotations, one per image

Output:
    <out>/images/{train,val,test}/<name>.jpg   resized so the long side is --max-side
    <out>/annotations/{train,val,test}.json    COCO, one category: 0 = drone
    <out>/splits/{train,val,test}.txt          image names in each split
    <out>/summary.json                         counts and settings

Split. Images are shuffled with --seed and split 70 / 10 / 20 into
train / val / test. That gives the same set sizes AutoUAVFormer reports
(9289 / 1327 / 2655 for 13,271 images). Like both papers, this is a random
per-image split, so frames from the same flight can land in train and test.

Resizing. Training runs at 640x640, so the 4K originals are shrunk to a long
side of 1280 (boxes scaled to match). This keeps the files small and the data
loader fast. Use --max-side 0 to keep the originals.

Needs only Python 3.8+ and Pillow, so it also runs on a Mac.
"""

import argparse
import json
import os
import random
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
SPLITS = ("train", "val", "test")


def parse_voc(xml_path):
    root = ET.parse(xml_path).getroot()
    fname = (root.findtext("filename") or "").strip()
    boxes = []
    for obj in root.iter("object"):
        bb = obj.find("bndbox")
        if bb is None:
            continue
        try:
            x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        except (TypeError, ValueError):
            continue
        boxes.append((x1, y1, x2, y2, (obj.findtext("name") or "").strip()))
    return fname, boxes


def index_images(src):
    by_stem = defaultdict(list)
    for p in Path(src).rglob("*"):
        if p.suffix.lower() in IMG_EXTS and not p.name.startswith("._"):
            by_stem[p.stem].append(p)
    return by_stem


def process(job):
    """Resize one image and scale its boxes. Runs in a worker process."""
    img_path, boxes, out_path, max_side = job
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        w0, h0 = im.size
        scale = 1.0
        if max_side and max(w0, h0) > max_side:
            scale = max_side / max(w0, h0)
            im = im.resize((round(w0 * scale), round(h0 * scale)), Image.BILINEAR)
        w, h = im.size
        im.save(out_path, quality=95)
    out_boxes = []
    for x1, y1, x2, y2, _ in boxes:
        x1, x2 = sorted((max(0.0, min(x1, w0)), max(0.0, min(x2, w0))))
        y1, y2 = sorted((max(0.0, min(y1, h0)), max(0.0, min(y2, h0))))
        bw, bh = (x2 - x1) * scale, (y2 - y1) * scale
        if bw >= 1 and bh >= 1:
            out_boxes.append([x1 * scale, y1 * scale, bw, bh])
    return out_path.name, w, h, out_boxes, (w0, h0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder holding the raw Det-Fly images and XML files")
    ap.add_argument("--out", default="data/detfly", help="output folder")
    ap.add_argument("--max-side", type=int, default=1280, help="resize long side to this; 0 keeps originals")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ratios", type=float, nargs=3, default=(0.7, 0.1, 0.2), metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--limit", type=int, default=0, help="use only N images (for a quick test)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    args = ap.parse_args()

    images = index_images(args.src)
    xmls = sorted(p for p in Path(args.src).rglob("*.xml") if not p.name.startswith("._"))
    if not xmls:
        sys.exit(f"No .xml annotation files found under {args.src}")
    if not images:
        sys.exit(f"No images found under {args.src}")

    items, problems = [], defaultdict(int)
    class_names = defaultdict(int)
    for xp in xmls:
        fname, boxes = parse_voc(xp)
        stem = Path(fname).stem if fname else xp.stem
        cands = images.get(stem) or images.get(xp.stem) or []
        if len(cands) != 1:
            problems["no image" if not cands else "several images with this name"] += 1
            continue
        if not boxes:
            problems["xml without boxes"] += 1
            continue
        for b in boxes:
            class_names[b[4]] += 1
        items.append((cands[0], boxes))

    names = [p.stem for p, _ in items]
    if len(set(names)) != len(names):
        sys.exit("Two annotated images share a file name; rename them before preparing.")

    items.sort(key=lambda t: t[0].stem)
    random.Random(args.seed).shuffle(items)
    if args.limit:
        items = items[: args.limit]
    n = len(items)
    n_train = round(n * args.ratios[0] / sum(args.ratios))
    n_val = round(n * args.ratios[1] / sum(args.ratios))
    split_items = {
        "train": items[:n_train],
        "val": items[n_train : n_train + n_val],
        "test": items[n_train + n_val :],
    }

    out = Path(args.out)
    for d in ("annotations", "splits", *[f"images/{s}" for s in SPLITS]):
        (out / d).mkdir(parents=True, exist_ok=True)

    summary = {
        "source": str(Path(args.src).resolve()),
        "seed": args.seed,
        "ratios": list(args.ratios),
        "max_side": args.max_side,
        "class_names_in_xml": dict(class_names),
        "skipped": dict(problems),
        "splits": {},
    }
    with Pool(args.workers) as pool:
        for split in SPLITS:
            jobs = [
                (img, boxes, out / "images" / split / f"{img.stem}.jpg", args.max_side)
                for img, boxes in split_items[split]
            ]
            coco = {
                "info": {"description": f"Det-Fly {split} (seed {args.seed})"},
                "images": [],
                "annotations": [],
                "categories": [{"id": 0, "name": "drone", "supercategory": "uav"}],
            }
            ann_id = 0
            for img_id, (fname, w, h, boxes, _) in enumerate(pool.imap(process, jobs, chunksize=8)):
                coco["images"].append({"id": img_id, "file_name": fname, "width": w, "height": h})
                for x, y, bw, bh in boxes:
                    coco["annotations"].append({
                        "id": ann_id, "image_id": img_id, "category_id": 0,
                        "bbox": [round(v, 2) for v in (x, y, bw, bh)],
                        "area": round(bw * bh, 2), "iscrowd": 0,
                    })
                    ann_id += 1
                if (img_id + 1) % 500 == 0:
                    print(f"  {split}: {img_id + 1}/{len(jobs)}", flush=True)
            (out / "annotations" / f"{split}.json").write_text(json.dumps(coco))
            (out / "splits" / f"{split}.txt").write_text(
                "\n".join(im["file_name"] for im in coco["images"]) + "\n"
            )
            summary["splits"][split] = {"images": len(coco["images"]), "boxes": ann_id}
            print(f"{split}: {len(coco['images'])} images, {ann_id} boxes")

    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if problems:
        print("WARNING: some annotation files were skipped, see 'skipped' above.")


if __name__ == "__main__":
    main()
