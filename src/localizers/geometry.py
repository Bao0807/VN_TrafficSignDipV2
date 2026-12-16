"""
Các hàm hình học khung chữ nhật (Bounding Box) dùng chung trong toàn hệ thống:
  - `compute_iou`: tính chỉ số chồng lấp Intersection over Union (IoU).
  - `nms_boxes`: khử trùng lặp khung chữ nhật (Non-Maximum Suppression).
"""

from __future__ import annotations

from src.pipeline import BBox


def compute_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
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


def nms_boxes(candidates: list[BBox], iou_threshold: float, max_boxes: int) -> list[BBox]:
    """Khử trùng lặp khung chữ nhật (Non-Maximum Suppression), giữ lại khung điểm cao nhất."""
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda b: (b.score, b.width * b.height), reverse=True)
    kept: list[BBox] = []
    for cand in ordered:
        c_tup = (float(cand.x1), float(cand.y1), float(cand.x2), float(cand.y2))
        overlaps = any(
            compute_iou(c_tup, (float(k.x1), float(k.y1), float(k.x2), float(k.y2))) >= iou_threshold
            for k in kept
        )
        if not overlaps:
            kept.append(cand)
            if len(kept) >= max_boxes:
                break
    return kept
