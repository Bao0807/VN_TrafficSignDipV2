"""
Bộ định vị biển báo giao thông Việt Nam thuần xử lý ảnh (`HSVContourLocalizer`),
kế thừa `BaseLocalizer` trong `src/pipeline.py`.

Nguyên lý 4 bước (không dùng mạng phát hiện học sâu):
  1. Chuẩn hóa tỷ lệ ảnh làm việc (chiều rộng tối đa `work_max_width = 960 px`) và khử nhiễu nhẹ,
     giúp tham số kernel bất biến độ phân giải và chạy nhanh ~10 ms/khung hình trên CPU.
  2. Chuyển sang không gian màu HSV và tách riêng 3 mặt nạ màu chuẩn QCVN 41:2019:
     - Đỏ (2 dải Hue quấn qua 0°/180°): Biển báo cấm & viền Biển nguy hiểm.
     - Xanh lam: Biển hiệu lệnh & Biển chỉ dẫn.
     - Vàng: Lõi Biển báo nguy hiểm.
  3. Biến đổi hình thái học (Opening khử nhiễu hạt -> Closing nối kín viền bị đứt) độc lập
     trên từng mặt nạ màu để 2 biển khác màu đặt sát nhau không bị dính thành 1 khối.
  4. Trích Contour ngoài (`RETR_EXTERNAL`), lọc theo hình học (kích thước, tỷ lệ cạnh,
     độ lấp đầy `extent`, độ lồi `solidity`, vị trí khung hình), nới biên +12% và áp dụng
     Non-Maximum Suppression (NMS theo IoU) gộp các khung trùng nhau.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from src.pipeline import BaseLocalizer, BBox


def compute_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    """Tính chỉ số Intersection over Union (IoU) giữa hai khung chữ nhật (x1, y1, x2, y2)."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return float(inter / max(union, 1e-6))


def _nms_boxes(candidates: list[BBox], iou_threshold: float, max_boxes: int) -> list[BBox]:
    """Khử trùng lặp khung chữ nhật (Non-Maximum Suppression) giữ lại khung có điểm hình học cao nhất."""
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda b: (b.score, b.width * b.height), reverse=True)
    kept: list[BBox] = []
    for cand in ordered:
        c_tup = (float(cand.x1), float(cand.y1), float(cand.x2), float(cand.y2))
        overlaps = False
        for k in kept:
            k_tup = (float(k.x1), float(k.y1), float(k.x2), float(k.y2))
            if compute_iou(c_tup, k_tup) >= iou_threshold:
                overlaps = True
                break
        if not overlaps:
            kept.append(cand)
            if len(kept) >= max_boxes:
                break
    return kept


class HSVContourLocalizer(BaseLocalizer):
    """Định vị nhiều biển báo trên ảnh toàn cảnh đường phố bằng lọc màu HSV + Morphology + Contour."""

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        cfg = params or {}
        self.work_max_width = int(cfg.get("work_max_width", 960))
        self.blur_ksize = int(cfg.get("blur_ksize", 3))

        self.red_low_1 = np.array(cfg.get("red_low_1", [0, 75, 50]), dtype=np.uint8)
        self.red_high_1 = np.array(cfg.get("red_high_1", [10, 255, 255]), dtype=np.uint8)
        self.red_low_2 = np.array(cfg.get("red_low_2", [165, 75, 50]), dtype=np.uint8)
        self.red_high_2 = np.array(cfg.get("red_high_2", [180, 255, 255]), dtype=np.uint8)

        self.blue_low = np.array(cfg.get("blue_low", [95, 80, 45]), dtype=np.uint8)
        self.blue_high = np.array(cfg.get("blue_high", [132, 255, 255]), dtype=np.uint8)

        self.yellow_low = np.array(cfg.get("yellow_low", [15, 80, 70]), dtype=np.uint8)
        self.yellow_high = np.array(cfg.get("yellow_high", [36, 255, 255]), dtype=np.uint8)

        self.open_k = int(cfg.get("morph_open_ksize", 3))
        self.close_k = int(cfg.get("morph_close_ksize", 5))

        self.min_box_side = int(cfg.get("min_box_side", 18))
        self.max_area_ratio = float(cfg.get("max_area_ratio", 0.35))
        ar_range = cfg.get("aspect_ratio_range", [0.55, 1.65])
        self.min_ar, self.max_ar = float(ar_range[0]), float(ar_range[1])
        self.min_extent = float(cfg.get("min_extent", 0.35))
        self.min_solidity = float(cfg.get("min_solidity", 0.55))
        self.max_bottom_y_ratio = float(cfg.get("max_bottom_y_ratio", 0.90))

        self.padding_ratio = float(cfg.get("padding_ratio", 0.12))
        self.nms_iou_threshold = float(cfg.get("nms_iou_threshold", 0.45))
        self.max_boxes = int(cfg.get("max_boxes", 12))

        # Lưu mặt nạ màu gần nhất phục vụ trực quan hóa & giải thích trên demo/báo cáo
        self.last_debug_masks: dict[str, np.ndarray] = {}

    def _build_color_masks(self, img_work_bgr: np.ndarray) -> dict[str, np.ndarray]:
        """Tạo 3 mặt nạ nhị phân sạch (Đỏ / Xanh lam / Vàng) sau lọc HSV + Morphology."""
        if self.blur_ksize >= 3:
            k = self.blur_ksize if self.blur_ksize % 2 == 1 else self.blur_ksize + 1
            smooth = cv2.GaussianBlur(img_work_bgr, (k, k), 0)
        else:
            smooth = img_work_bgr

        hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)

        # Mặt nạ màu Đỏ gồm 2 miền Hue (0..10 và 165..180)
        red_1 = cv2.inRange(hsv, self.red_low_1, self.red_high_1)
        red_2 = cv2.inRange(hsv, self.red_low_2, self.red_high_2)
        mask_red = cv2.bitwise_or(red_1, red_2)
        mask_blue = cv2.inRange(hsv, self.blue_low, self.blue_high)
        mask_yellow = cv2.inRange(hsv, self.yellow_low, self.yellow_high)

        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.open_k, self.open_k))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.close_k, self.close_k))

        masks: dict[str, np.ndarray] = {}
        for name, raw_mask in (("red", mask_red), ("blue", mask_blue), ("yellow", mask_yellow)):
            cleaned = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, k_open)
            cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_close)
            masks[name] = cleaned

        # Ảnh màu tổng hợp 3 mặt nạ (Đỏ / Xanh / Vàng trên nền đen) để trực quan hóa
        h, w = img_work_bgr.shape[:2]
        combined_vis = np.zeros((h, w, 3), dtype=np.uint8)
        combined_vis[masks["red"] > 0] = (50, 50, 235)      # Đỏ (BGR)
        combined_vis[masks["blue"] > 0] = (235, 130, 40)    # Xanh lam (BGR)
        combined_vis[masks["yellow"] > 0] = (30, 210, 245)  # Vàng (BGR)
        masks["combined_vis"] = combined_vis
        return masks

    def locate(self, img: np.ndarray) -> list[BBox]:
        """Phát hiện danh sách `BBox` chứa biển báo trên ảnh toàn cảnh đường phố (BGR)."""
        orig_h, orig_w = img.shape[:2]
        if orig_w > self.work_max_width:
            scale = self.work_max_width / float(orig_w)
            work_w = self.work_max_width
            work_h = max(1, int(round(orig_h * scale)))
            work_img = cv2.resize(img, (work_w, work_h), interpolation=cv2.INTER_AREA)
        else:
            scale = 1.0
            work_w, work_h = orig_w, orig_h
            work_img = img

        inv_scale = 1.0 / scale
        frame_area = float(work_w * work_h)
        masks = self._build_color_masks(work_img)
        self.last_debug_masks = masks

        candidates: list[BBox] = []

        for color_name in ("red", "yellow", "blue"):
            contours, _ = cv2.findContours(
                masks[color_name], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for cnt in contours:
                x, y, bw, bh = cv2.boundingRect(cnt)
                if bw < self.min_box_side or bh < self.min_box_side:
                    continue

                rect_area = float(bw * bh)
                if rect_area / frame_area > self.max_area_ratio:
                    continue

                # Loại bỏ vùng nằm sát mép đáy (thường là mặt đường/nắp ca-pô xe)
                center_y = y + bh * 0.5
                if center_y > work_h * self.max_bottom_y_ratio:
                    continue

                ar = bw / float(bh)
                if ar < self.min_ar or ar > self.max_ar:
                    continue

                cnt_area = float(cv2.contourArea(cnt))
                extent = cnt_area / max(rect_area, 1.0)
                if extent < self.min_extent:
                    continue

                hull = cv2.convexHull(cnt)
                hull_area = float(cv2.contourArea(hull))
                solidity = cnt_area / max(hull_area, 1.0)
                if solidity < self.min_solidity:
                    continue

                # Điểm ưu tiên hình học: tròn/tam giác/vuông đặc và tỷ lệ gần 1:1 có điểm cao hơn
                ar_score = max(0.0, 1.0 - abs(1.0 - ar) * 0.5)
                geom_score = round(0.45 * solidity + 0.35 * min(extent / 0.78, 1.0) + 0.20 * ar_score, 4)

                # Quy đổi ngược về tọa độ ảnh gốc và nới biên +12% khớp dữ liệu huấn luyện
                ox1 = x * inv_scale
                oy1 = y * inv_scale
                ox2 = (x + bw) * inv_scale
                oy2 = (y + bh) * inv_scale
                pad_x = (ox2 - ox1) * self.padding_ratio
                pad_y = (oy2 - oy1) * self.padding_ratio

                px1 = max(0, int(round(ox1 - pad_x)))
                py1 = max(0, int(round(oy1 - pad_y)))
                px2 = min(orig_w, int(round(ox2 + pad_x)))
                py2 = min(orig_h, int(round(oy2 + pad_y)))

                candidates.append(BBox(x1=px1, y1=py1, x2=px2, y2=py2, score=geom_score))

        return _nms_boxes(
            candidates=candidates,
            iou_threshold=self.nms_iou_threshold,
            max_boxes=self.max_boxes,
        )
