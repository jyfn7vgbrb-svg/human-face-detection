import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from blur_faces import blur_boxes  # noqa: E402
from prepare_data import convert, to_yolo  # noqa: E402


def test_to_yolo_normalizes_box():
    assert to_yolo(10, 20, 30, 60, 100, 200) == pytest.approx((0.2, 0.2, 0.2, 0.2))


def test_to_yolo_clips_and_drops_empty_boxes():
    assert to_yolo(-10, 0, 50, 100, 100, 100) == pytest.approx((0.25, 0.5, 0.5, 1.0))
    assert to_yolo(5, 5, 5, 40, 100, 100) is None


def test_convert_keeps_all_faces_and_separates_splits(tmp_path):
    data, out = tmp_path / "data", tmp_path / "yolo"
    (data / "images").mkdir(parents=True)
    rows = []
    for name in ["a.jpg", "a.png", "b.jpg", "c.jpg", "d.jpg"]:
        Image.new("RGB", (100, 80)).save(data / "images" / name)
        rows += [[name, 100, 80, 10, 10, 40, 40], [name, 100, 80, 50, 10, 90, 60]]
    cols = ["image_name", "width", "height", "x0", "y0", "x1", "y1"]
    pd.DataFrame(rows, columns=cols).to_csv(data / "faces.csv", index=False)

    stats = convert(data, out)

    assert stats == {"val": {"images": 1, "faces": 2}, "train": {"images": 4, "faces": 8}}
    train = {p.stem for p in (out / "labels/train").iterdir()}
    val = {p.stem for p in (out / "labels/val").iterdir()}
    assert not train & val and len(train | val) == 5


def test_blur_changes_only_the_face_area():
    image = np.random.default_rng(0).integers(0, 255, (100, 100, 3), dtype=np.uint8)
    result = blur_boxes(image, [(20, 20, 60, 60)], margin=0)
    assert not np.array_equal(result[20:60, 20:60], image[20:60, 20:60])
    result[20:60, 20:60] = image[20:60, 20:60]
    assert np.array_equal(result, image)
