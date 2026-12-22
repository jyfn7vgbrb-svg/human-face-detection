"""Anonymize photos: detect every face and blur it.

Usage:
    python src/blur_faces.py --source path/to/images --out blurred
"""
import argparse
from pathlib import Path

import cv2


def blur_boxes(image, boxes, margin: float = 0.1):
    """Return a copy of the image with every (x0, y0, x1, y1) box blurred."""
    out = image.copy()
    height, width = out.shape[:2]
    for x0, y0, x1, y1 in boxes:
        dx, dy = (x1 - x0) * margin, (y1 - y0) * margin
        x0, y0 = max(int(x0 - dx), 0), max(int(y0 - dy), 0)
        x1, y1 = min(int(x1 + dx), width), min(int(y1 + dy), height)
        if x1 <= x0 or y1 <= y0:
            continue
        # The kernel grows with the face, so large faces are hidden as well.
        k = max(x1 - x0, y1 - y0) // 2 * 2 + 1
        out[y0:y1, x0:x1] = cv2.GaussianBlur(out[y0:y1, x0:x1], (k, k), 0)
    return out


if __name__ == "__main__":
    from ultralytics import YOLO

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", required=True, help="image or folder of images")
    parser.add_argument("--weights", default="runs/face_detector/weights/best.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--out", type=Path, default=Path("blurred"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    total = 0
    for r in YOLO(args.weights).predict(args.source, conf=args.conf, stream=True):
        boxes = r.boxes.xyxy.tolist()
        total += len(boxes)
        cv2.imwrite(str(args.out / Path(r.path).name), blur_boxes(r.orig_img, boxes))
    print(f"{total} faces blurred, images saved to {args.out}")
