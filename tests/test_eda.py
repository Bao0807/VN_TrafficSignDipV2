"""
Kiểm thử nhanh cho mô-đun `src/data/eda.py` bằng bộ dữ liệu giả lập nhỏ (tạm thời)
để đảm bảo notebook `01_eda.ipynb` chạy trơn tru trên Google Colab mà không gặp lỗi cú pháp hay đường dẫn.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.data.eda import run_eda


def test_run_eda_on_synthetic_yolo_dataset(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    images_dir = raw_dir / "images"
    labels_dir = raw_dir / "labels"
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)

    # Tạo file classes_vie.txt giả lập 3 lớp
    (raw_dir / "classes_vie.txt").write_text(
        "Cấm đi ngược chiều\nCấm rẽ trái\nDừng lại\n",
        encoding="utf-8",
    )

    # Tạo 3 ảnh và 3 file nhãn YOLO (trong đó ảnh 1 có 2 biển báo, lớp 2 có 0 mẫu)
    for i in range(3):
        img = np.full((200, 300, 3), 120 + i * 20, dtype=np.uint8)
        cv2.imwrite(str(images_dir / f"img_{i}.jpg"), img)

    (labels_dir / "img_0.txt").write_text(
        "0 0.5 0.5 0.2 0.3\n1 0.2 0.3 0.15 0.2\n",
        encoding="utf-8",
    )
    (labels_dir / "img_1.txt").write_text("0 0.6 0.4 0.25 0.25\n", encoding="utf-8")
    (labels_dir / "img_2.txt").write_text("", encoding="utf-8")  # nhãn rỗng

    # File config tạm trỏ thư mục reports vào tmp_path để không ghi đè reports thật
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"""
project:
  seed: 42
paths:
  raw_dir: "{raw_dir.as_posix()}"
  tables_dir: "{(tmp_path / 'tables').as_posix()}"
  figures_dir: "{(tmp_path / 'figures').as_posix()}"
dataset:
  min_samples_threshold: 15
  bbox_padding_ratio: 0.12
""",
        encoding="utf-8",
    )

    summary = run_eda(raw_dir=raw_dir, config_path=cfg_path)
    assert summary["total_classes_in_file"] == 3
    assert summary["total_images_found"] == 3
    assert summary["labeled_images_count"] == 2
    assert summary["empty_label_files_count"] == 1
    assert summary["total_instances"] == 3
    assert summary["multi_sign_images_count"] == 1
    assert summary["imbalance"]["zero_instance_classes_count"] == 1
    assert (tmp_path / "tables" / "eda_summary.json").exists()
    assert (tmp_path / "tables" / "eda_class_distribution.csv").exists()
    assert (tmp_path / "figures" / "fig_3_1_class_distribution.png").exists()
    assert (tmp_path / "figures" / "fig_3_4_cropped_samples_grid.png").exists()
