<div align="center">

<img src="assets/banner.svg" alt="Illustration: two detected faces in boxes and one blurred face" width="100%">

# 🙂 Human Face Detection with YOLOv8

**Finding faces in photos with a fine-tuned YOLOv8 model, and blurring them for privacy**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?logo=kaggle&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

---

## 📌 Overview

A COCO-pretrained **YOLOv8s** model is fine-tuned (transfer learning) to detect human faces, using the Kaggle
[Human Faces (Object Detection)](https://www.kaggle.com/datasets/sbaghbidi/human-faces-object-detection) dataset.

1. **Explore** the images and face boxes
2. **Convert** the CSV annotations to YOLO format, with an 80/20 split by image
3. **Train** YOLOv8 and **evaluate** it with Precision, Recall, mAP50 and mAP50-95
4. **Predict** on new images or video and export the boxes to CSV
5. **Blur** detected faces to anonymize photos

## 📂 Dataset format

The converter looks for a CSV with one row per face and these columns:

| Column | Meaning |
|--------|---------|
| `image_name` | Image file name |
| `width`, `height` | Image size in pixels (optional, read from the image if missing) |
| `x0`, `y0`, `x1`, `y1` | Top-left and bottom-right corners of the face box |

The dataset itself is not stored in this repository.

## 🗂 Project structure

```
human-face-detection/
├── notebooks/
│   └── human_face_detection.ipynb   # full pipeline for Kaggle
├── assets/
│   └── banner.svg
├── src/
│   ├── prepare_data.py              # CSV → YOLO format + train/val split
│   ├── train.py                     # fine-tune and evaluate YOLOv8
│   ├── predict.py                   # inference + predictions.csv
│   └── blur_faces.py                # face anonymization
├── tests/
│   └── test_pipeline.py
├── requirements.txt
├── LICENSE
└── README.md
```

## 🚀 Quick start

### Option 1: Kaggle
Import `notebooks/human_face_detection.ipynb` on Kaggle, add the dataset
`sbaghbidi/human-faces-object-detection`, turn on **GPU** and **Internet**, and run all cells.

### Option 2: Local
```bash
git clone https://github.com/jyfn7vgbrb-svg/human-face-detection.git
cd human-face-detection
pip install -r requirements.txt

# download the dataset from Kaggle and unzip it into ./data
python src/prepare_data.py --data-dir data
python src/train.py --epochs 50 --device 0      # use --device cpu without a GPU
python src/predict.py --source path/to/images
python src/blur_faces.py --source path/to/images --out blurred
```

Run the tests with `python -m pytest`.

## 📊 Results

Fine-tuned **YOLOv8s** (up to 50 epochs, image size 640) on a Kaggle Tesla T4,
evaluated on the validation split of 440 images with 686 faces:

| Metric | Value |
|--------|-------|
| Precision | **0.908** |
| Recall | **0.950** |
| mAP50 | **0.961** |
| mAP50-95 | **0.719** |

Inference takes about 7.6 ms per image on the T4. The best checkpoint was selected on this
same split, so results on completely new photos may be somewhat lower.

## ⚠️ Limitations

The detector can miss small, covered or turned faces, so check blurred photos by eye before publishing them.

## 🛠 Tech stack

Python · Ultralytics YOLOv8 · PyTorch · OpenCV · Pandas · Matplotlib

## 👤 Author

**Erik Hovhannisyan** · [GitHub](https://github.com/jyfn7vgbrb-svg)

## 📄 License

The code is licensed under the [MIT License](LICENSE).
