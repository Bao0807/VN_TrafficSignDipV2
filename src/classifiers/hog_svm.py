"""
Mô hình M1 (Baseline xử lý ảnh truyền thống): HOG + SVM.
Sử dụng 100% thư viện chính thức:
  - Trích xuất đặc trưng: `skimage.feature.hog` (Dalal & Triggs, CVPR 2005)
  - Bộ phân loại: `sklearn.svm.SVC` kết hợp `StandardScaler` trong `sklearn.pipeline.Pipeline`
  - Lưu trữ trọng số: định dạng `joblib` (`weights/hog_svm.joblib`)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from skimage.feature import hog

from src.pipeline import BaseClassifier, Prediction
from src.utils import resolve_path


def extract_hog_features(img_rgb_01: np.ndarray, hog_cfg: dict[str, Any]) -> np.ndarray:
    """
    Trích xuất vector đặc trưng HOG (Histogram of Oriented Gradients) từ ảnh RGB [0, 1] kích thước 64×64.

    Tham số quan trọng (đọc từ `configs/config.yaml` -> `models.hog_svm`):
      - `orientations`    : số lượng bin hướng gradient (mặc định 9 bin trong [0°, 180°])
      - `pixels_per_cell` : kích thước mỗi ô tế bào (8×8 pixel)
      - `cells_per_block` : kích thước khối chuẩn hóa cục bộ (2×2 ô)
      - `block_norm`      : chuẩn hóa khối `"L2-Hys"` giúp bền vững với thay đổi độ sáng
      - `use_color_channels`: True -> lấy gradient cực đại trên 3 kênh RGB (Dalal & Triggs 2005)
    """
    orientations = int(hog_cfg.get("orientations", 9))
    ppc = tuple(int(x) for x in hog_cfg.get("pixels_per_cell", [8, 8]))
    cpb = tuple(int(x) for x in hog_cfg.get("cells_per_block", [2, 2]))
    block_norm = str(hog_cfg.get("block_norm", "L2-Hys"))
    use_color = bool(hog_cfg.get("use_color_channels", True))

    if use_color and img_rgb_01.ndim == 3:
        feat = hog(
            img_rgb_01,
            orientations=orientations,
            pixels_per_cell=ppc,
            cells_per_block=cpb,
            block_norm=block_norm,
            channel_axis=-1,
            feature_vector=True,
        )
    else:
        gray = (
            np.dot(img_rgb_01[..., :3], [0.299, 0.587, 0.114])
            if img_rgb_01.ndim == 3
            else img_rgb_01
        )
        feat = hog(
            gray,
            orientations=orientations,
            pixels_per_cell=ppc,
            cells_per_block=cpb,
            block_norm=block_norm,
            feature_vector=True,
        )
    return feat.astype(np.float32)


class HogSvmClassifier(BaseClassifier):
    """Bộ phân loại biển báo M1: HOG (`scikit-image`) + SVM (`scikit-learn`)."""

    def __init__(
        self,
        config: dict[str, Any],
        classes_map: dict[int, dict[str, Any]],
        weights_path: str | Path | None = None,
    ) -> None:
        self.config = config
        self.classes_map = classes_map
        self.hog_cfg = config["models"]["hog_svm"]
        self.top_k = int(config["pipeline"].get("top_k", 3))

        w_path = resolve_path(
            weights_path if weights_path is not None else self.hog_cfg["weights_path"]
        )
        if not w_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy trọng số M1 (HOG+SVM) tại: {w_path}. "
                "Hãy chạy huấn luyện `python -m src.training.train_svm` trước."
            )

        bundle = joblib.load(w_path)
        if isinstance(bundle, dict) and "model" in bundle:
            self.model = bundle["model"]
            # Giữ đúng cấu hình HOG đã dùng lúc huấn luyện để tránh lệch chiều đặc trưng
            if "hog_cfg" in bundle:
                self.hog_cfg = bundle["hog_cfg"]
        else:
            self.model = bundle

        self.class_ids: np.ndarray = np.asarray(self.model.classes_, dtype=np.int64)

    def predict(self, img: np.ndarray) -> Prediction:
        """Nhận ảnh đã tiền xử lý (RGB float32 [0, 1], 64×64) và trả về Prediction."""
        feat = extract_hog_features(img, self.hog_cfg).reshape(1, -1)
        probs = self.model.predict_proba(feat)[0]

        order = np.argsort(probs)[::-1]
        k = min(self.top_k, len(order))

        top_k_list: list[dict[str, Any]] = []
        for idx in order[:k]:
            cid = int(self.class_ids[int(idx)])
            info = self.classes_map.get(cid, {})
            top_k_list.append(
                {
                    "label_id": cid,
                    "label_name": str(info.get("name", f"Lớp {cid}")),
                    "group_name": str(info.get("group", "Khác")),
                    "confidence": round(float(probs[int(idx)]), 4),
                }
            )

        best = top_k_list[0]
        return Prediction(
            label_id=best["label_id"],
            label_name=best["label_name"],
            group_name=best["group_name"],
            confidence=best["confidence"],
            top_k=top_k_list,
        )
