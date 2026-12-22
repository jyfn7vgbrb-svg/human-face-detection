"""Detect faces in an image, folder or video and export the boxes to CSV.

Usage:
    python src/predict.py --source path/to/images
"""
import argparse
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

COLUMNS = ["source", "frame", "x0", "y0", "x1", "y1", "confidence"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", required=True)
    parser.add_argument("--weights", default="runs/face_detector/weights/best.pt")
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--out", default="predictions.csv")
    args = parser.parse_args()

    rows = []
    results = YOLO(args.weights).predict(args.source, conf=args.conf, save=True, stream=True)
    for frame, r in enumerate(results):
        for box, conf in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
            rows.append([Path(r.path).name, frame, *(round(v, 1) for v in box), round(conf, 3)])
    pd.DataFrame(rows, columns=COLUMNS).to_csv(args.out, index=False)
    print(f"{len(rows)} faces saved to {args.out}")
