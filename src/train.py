"""Fine-tune a COCO-pretrained YOLOv8 model on the face dataset.

Usage:
    python src/train.py --epochs 50 --device 0
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="yolo_dataset/data.yaml")
    parser.add_argument("--model", default="yolov8s.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="0 for the first GPU, cpu for no GPU")
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=args.device, patience=15, seed=42,
                project=str(Path("runs").resolve()), name="face_detector", exist_ok=True)

    box = model.val(data=args.data, device=args.device).box
    print(f"Precision: {box.mp:.3f} | Recall: {box.mr:.3f} | "
          f"mAP50: {box.map50:.3f} | mAP50-95: {box.map:.3f}")
