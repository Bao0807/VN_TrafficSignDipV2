"""
Kiểm thử toàn diện cho `src/data/prepare_dataset.py`:
- Bảo đảm chia Train/Val/Test theo ẢNH GỐC (tuyệt đối không rò rỉ dữ liệu giữa 3 tập).
- Bảo đảm lớp hiếm có đúng 3 ảnh (giống lớp [44] Nguy hiểm khác) và 5 ảnh (giống lớp [51])
  vẫn xuất hiện tối thiểu 1 mẫu ở cả Train, Val và Test.
- Bảo đảm crop với padding +12%, lọc bbox < 8 px, lưu đúng cấu trúc `<split>/<class_id:02d>/*.png`,
  và xuất đầy đủ bảng thống kê + ảnh mẫu demo.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.data.prepare_dataset import (
    iterative_stratified_image_split,
    prepare_dataset,
)


def test_iterative_stratified_image_split_preserves_rare_classes_and_no_leakage() -> None:
    # Mô phỏng: lớp 0 có 3 ảnh (siêu hiếm), lớp 1 có 5 ảnh, lớp 2 có 30 ảnh (trong đó có ảnh đa nhãn)
    image_to_classes: dict[str, Counter[int]] = {}
    for i in range(3):
        image_to_classes[f"rare3_{i}.jpg"] = Counter({0: 1, 2: 1})
    for i in range(5):
        image_to_classes[f"rare5_{i}.jpg"] = Counter({1: 1, 2: 1})
    for i in range(25):
        image_to_classes[f"common_{i}.jpg"] = Counter({2: 2})

    assignment = iterative_stratified_image_split(image_to_classes, 0.70, 0.15, 0.15, seed=42)
    assert set(assignment.keys()) == set(image_to_classes.keys())

    # Đếm phân bố từng lớp ở 3 tập
    per_split: dict[str, Counter[int]] = {"train": Counter(), "val": Counter(), "test": Counter()}
    for img, sp in assignment.items():
        per_split[sp] += image_to_classes[img]

    # Mọi lớp kể cả lớp 3 ảnh phải có mặt ở cả 3 tập
    for cid in (0, 1, 2):
        assert per_split["train"][cid] >= 1
        assert per_split["val"][cid] >= 1
        assert per_split["test"][cid] >= 1

    # Lớp 0 (3 ảnh) phải chia chính xác 1/1/1
    assert per_split["train"][0] == 1
    assert per_split["val"][0] == 1
    assert per_split["test"][0] == 1
    # Lớp 1 (5 ảnh) phải chia 3/1/1
    assert per_split["train"][1] == 3
    assert per_split["val"][1] == 1
    assert per_split["test"][1] == 1


def test_prepare_dataset_end_to_end(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    images_dir = raw_dir / "images"
    labels_dir = raw_dir / "labels"
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)

    # Tạo 12 ảnh giả lập với 3 lớp (trong đó lớp 44 chỉ có 3 ảnh, lớp 10 có 1 bbox siêu nhỏ 5px phải bị lọc)
    for i in range(12):
        img = np.full((300, 400, 3), 100 + i * 10, dtype=np.uint8)
        cv2.imwrite(str(images_dir / f"img_{i:02d}.jpg"), img)

        lines = []
        # Lớp 10 (xuất hiện ở mọi ảnh)
        lines.append("10 0.5 0.5 0.15 0.20")
        # Lớp 2 (xuất hiện ở 8 ảnh)
        if i < 8:
            lines.append("2 0.25 0.30 0.12 0.16")
        # Lớp 44 siêu hiếm (đúng 3 ảnh)
        if i in (0, 4, 8):
            lines.append("44 0.75 0.60 0.12 0.16")
        # Thêm 1 bbox siêu nhỏ (4px × 3px < 8px) ở ảnh 0 để kiểm tra lọc nhiễu
        if i == 0:
            lines.append("10 0.10 0.10 0.01 0.01")
        (labels_dir / f"img_{i:02d}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Tạo classes.json tạm
    classes_path = tmp_path / "classes.json"
    classes_path.write_text(
        json.dumps(
            {
                "classes": {
                    "2": {"name": "Cấm đi ngược chiều", "group": "Biển báo cấm", "qcvn_code": "P.102"},
                    "10": {"name": "Cấm dừng và đỗ xe", "group": "Biển báo cấm", "qcvn_code": "P.130"},
                    "44": {"name": "Nguy hiểm khác", "group": "Biển báo nguy hiểm", "qcvn_code": "W.247"},
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    cfg_path = tmp_path / "config.yaml"
    out_dir = tmp_path / "processed"
    cfg_path.write_text(
        f"""
project:
  seed: 42
paths:
  raw_dir: "{raw_dir.as_posix()}"
  processed_dir: "{out_dir.as_posix()}"
  classes_file: "{classes_path.as_posix()}"
  tables_dir: "{(tmp_path / 'tables').as_posix()}"
  figures_dir: "{(tmp_path / 'figures').as_posix()}"
  sample_images_dir: "{(tmp_path / 'samples').as_posix()}"
dataset:
  bbox_padding_ratio: 0.12
  train_ratio: 0.70
  val_ratio: 0.15
  test_ratio: 0.15
  min_samples_threshold: 15
  min_bbox_size_px: 8
  drop_class_ids: []
  merge_class_map: {{}}
""",
        encoding="utf-8",
    )

    summary = prepare_dataset(raw_dir=raw_dir, processed_dir=out_dir, config_path=cfg_path)
    assert summary["zero_image_leakage_verified"] is True
    assert summary["filtered_too_small_boxes"] == 1
    assert summary["total_cropped_images"] == 12 + 8 + 3
    assert summary["classes_in_train"] == 3
    assert summary["classes_in_val"] == 3
    assert summary["classes_in_test"] == 3
    assert summary["missing_in_any_split"] == []

    # Kiểm tra ảnh gốc không bao giờ trùng giữa các tập trong metadata.csv
    df = pd.read_csv(out_dir / "metadata.csv")
    img_splits = df.groupby("source_image")["split"].nunique()
    assert (img_splits == 1).all()

    # Kiểm tra cấu trúc lưu trữ PNG và bảng/hình đầu ra
    assert any((out_dir / "train" / "44").glob("*.png"))
    assert any((out_dir / "val" / "44").glob("*.png"))
    assert any((out_dir / "test" / "44").glob("*.png"))
    assert (tmp_path / "tables" / "table_3_1_split_by_class.csv").exists()
    assert (tmp_path / "tables" / "table_3_2_group_distribution.csv").exists()
    assert (tmp_path / "figures" / "fig_3_5_split_by_group.png").exists()
    assert (tmp_path / "samples" / "samples_manifest.json").exists()
