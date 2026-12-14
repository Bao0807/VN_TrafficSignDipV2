"""
Bộ định vị mặc định: coi toàn bộ ảnh đầu vào là một biển báo duy nhất.
Phù hợp cho bài toán Recognition/Classification khi người dùng tải lên ảnh biển báo đã cắt sẵn.

Sau này khi mở rộng phần camera xe máy/xe hơi giả lập, chỉ cần thêm file
`src/localizers/hsv_contour.py` (kế thừa BaseLocalizer) mà KHÔNG sửa code tiền xử lý hay mô hình.
"""

from __future__ import annotations

import numpy as np

from src.pipeline import BaseLocalizer, BBox


class FullImageLocalizer(BaseLocalizer):
    """Trả về đúng một BBox bao phủ toàn bộ khung ảnh đầu vào."""

    def locate(self, img: np.ndarray) -> list[BBox]:
        h, w = img.shape[:2]
        return [BBox(x1=0, y1=0, x2=w, y2=h, score=1.0)]
