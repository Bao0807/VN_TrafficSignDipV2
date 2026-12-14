"""
Các hàm tiện ích dùng chung trong toàn bộ dự án:
- Đọc file cấu hình YAML (configs/config.yaml)
- Đọc bảng ánh xạ lớp tiếng Việt và nhóm biển (configs/classes.json)
- Quy đổi đường dẫn tương đối sang tuyệt đối so với thư mục gốc dự án
- Đọc/ghi ảnh OpenCV an toàn với đường dẫn có dấu tiếng Việt trên Windows
- Cố định hạt giống ngẫu nhiên (seed) để đảm bảo tái lập kết quả thí nghiệm
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

# Thư mục gốc của dự án (VietnameseTrafficSign/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_path(path_like: str | Path, base_dir: Path | None = None) -> Path:
    """Chuyển đường dẫn tương đối (so với gốc dự án) thành đường dẫn tuyệt đối."""
    path = Path(path_like)
    if path.is_absolute():
        return path
    root = base_dir if base_dir is not None else PROJECT_ROOT
    return (root / path).resolve()


def load_config(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Đọc toàn bộ tham số dự án từ file YAML."""
    full_path = resolve_path(config_path)
    if not full_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình: {full_path}")
    with full_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"File cấu hình không hợp lệ (cần dạng từ điển YAML): {full_path}")
    return config


def load_classes(classes_path: str | Path = "configs/classes.json") -> dict[int, dict[str, Any]]:
    """
    Đọc file configs/classes.json và trả về từ điển khóa là int(class_id).

    Cấu trúc mỗi phần tử:
        {
            0: {
                "code": "P.102",
                "name": "Cấm đi ngược chiều",
                "group": "Biển báo cấm",
                ...
            }
        }
    """
    full_path = resolve_path(classes_path)
    if not full_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file ánh xạ lớp: {full_path}")
    with full_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    classes_dict = raw.get("classes", raw)
    result: dict[int, dict[str, Any]] = {}
    for k, v in classes_dict.items():
        if str(k).startswith("_"):
            continue
        result[int(k)] = v
    return result


def set_global_seed(seed: int = 42) -> None:
    """Cố định seed cho Python, NumPy và TensorFlow (nếu đã cài) để tái lập thí nghiệm."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:
        # Không bắt buộc có TensorFlow khi chạy các bước không dùng Deep Learning
        pass


def read_image_bgr(image_path: str | Path) -> np.ndarray:
    """
    Đọc ảnh ở định dạng BGR an toàn với đường dẫn có ký tự Unicode/tiếng Việt trên Windows.
    (cv2.imread mặc định thường lỗi với đường dẫn có dấu trên Windows.)
    """
    full_path = Path(image_path)
    if not full_path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp ảnh: {full_path}")
    data = np.fromfile(str(full_path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Không thể giải mã ảnh (tệp lỗi hoặc không phải định dạng ảnh): {full_path}")
    return img


def write_image_bgr(image_path: str | Path, img_bgr: np.ndarray) -> None:
    """Ghi ảnh BGR ra đĩa an toàn với đường dẫn có ký tự Unicode/tiếng Việt."""
    full_path = Path(image_path)
    full_path.parent.mkdir(parents=True, exist_ok=True)
    ext = full_path.suffix if full_path.suffix else ".png"
    success, encoded = cv2.imencode(ext, img_bgr)
    if not success:
        raise IOError(f"Không thể mã hóa ảnh để lưu tại: {full_path}")
    encoded.tofile(str(full_path))
