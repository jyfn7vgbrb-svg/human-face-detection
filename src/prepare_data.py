"""Convert the CSV face annotations to YOLO format and split into train/val.

Usage:
    python src/prepare_data.py --data-dir data --out yolo_dataset
"""
import argparse
import random
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
REQUIRED = {"image_name", "x0", "y0", "x1", "y1"}


def find_annotations(data_dir: Path) -> Path:
    """Return the first CSV under data_dir that has the expected columns."""
    for path in sorted(data_dir.rglob("*.csv")):
        if REQUIRED <= set(pd.read_csv(path, nrows=0).columns):
            return path
    raise FileNotFoundError(f"No CSV with columns {sorted(REQUIRED)} under {data_dir}")


def to_yolo(x0, y0, x1, y1, width, height):
    """Pixel corners -> normalized (cx, cy, w, h). None if the box is empty."""
    x0, x1 = sorted((min(max(x0, 0), width), min(max(x1, 0), width)))
    y0, y1 = sorted((min(max(y0, 0), height), min(max(y1, 0), height)))
    if x1 <= x0 or y1 <= y0:
        return None
    return ((x0 + x1) / 2 / width, (y0 + y1) / 2 / height,
            (x1 - x0) / width, (y1 - y0) / height)


def convert(data_dir: Path, out_dir: Path, val_ratio: float = 0.2, seed: int = 42) -> dict:
    """Build the YOLO dataset and return the number of images and faces per split."""
    df = pd.read_csv(find_annotations(data_dir))
    images = {p.name: p for p in data_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS}
    groups = {name: g for name, g in df.groupby("image_name") if name in images}
    if not groups:
        raise RuntimeError("None of the annotated images were found on disk")

    # Split by image, so faces from one photo never end up in both sets.
    names = sorted(groups)
    random.Random(seed).shuffle(names)
    n_val = max(1, int(len(names) * val_ratio))
    splits = {"val": names[:n_val], "train": names[n_val:]}

    if out_dir.exists():
        shutil.rmtree(out_dir)
    stats = {}
    for split, split_names in splits.items():
        img_dir, lbl_dir = out_dir / "images" / split, out_dir / "labels" / split
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)
        faces = 0
        for name in split_names:
            src, group = images[name], groups[name]
            if {"width", "height"} <= set(group.columns):
                width, height = group.iloc[0][["width", "height"]]
            else:
                with Image.open(src) as im:
                    width, height = im.size
            boxes = [to_yolo(r.x0, r.y0, r.x1, r.y1, width, height) for r in group.itertuples()]
            lines = ["0 " + " ".join(f"{v:.6f}" for v in b) for b in boxes if b]
            faces += len(lines)
            # Keep the extension in the stem: a.jpg and a.png need separate labels.
            stem = f"{src.stem}_{src.suffix[1:].lower()}"
            shutil.copy(src, img_dir / f"{stem}{src.suffix.lower()}")
            (lbl_dir / f"{stem}.txt").write_text("\n".join(lines))
        stats[split] = {"images": len(split_names), "faces": faces}

    (out_dir / "data.yaml").write_text(
        f"path: {out_dir.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: face\n"
    )
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("yolo_dataset"))
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()) and not (args.out / "data.yaml").exists():
        parser.error(f"{args.out} exists and is not a dataset made by this script")
    print(convert(args.data_dir, args.out, args.val_ratio, args.seed))
