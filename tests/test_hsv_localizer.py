"""
Kiểm thử đơn vị cho MR-1: `HSVContourLocalizer` và tích hợp trực tiếp qua `src/pipeline.py`.
"""

from __future__ import annotations

import cv2
import numpy as np

from src.localizers.hsv_contour import HSVContourLocalizer, compute_iou
from src.pipeline import TrafficSignPipeline, create_localizer
from src.utils import load_config


def test_compute_iou_exact_and_disjoint() -> None:
    assert compute_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert compute_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert abs(compute_iou((0, 0, 10, 10), (5, 0, 15, 10)) - (50.0 / 150.0)) < 1e-5


def test_hsv_localizer_detects_red_blue_yellow_signs() -> None:
    cfg = load_config("configs/config.yaml")
    loc = create_localizer(cfg, "hsv_contour")
    assert isinstance(loc, HSVContourLocalizer)

    # Tạo ảnh đường phố giả lập nền xám 540×960 chứa 3 biển: Đỏ (tròn), Xanh lam (tròn), Vàng (tam giác)
    img = np.full((540, 960, 3), 120, dtype=np.uint8)
    # 1. Biển cấm tròn đỏ (tâm 200, 200, bán kính 45)
    cv2.circle(img, (200, 200), 45, (30, 30, 220), -1)
    cv2.rectangle(img, (170, 192), (230, 208), (245, 245, 245), -1)
    # 2. Biển hiệu lệnh tròn xanh lam (tâm 500, 200, bán kính 45)
    cv2.circle(img, (500, 200), 45, (215, 95, 20), -1)
    # 3. Biển nguy hiểm tam giác vàng viền đỏ (vùng 750, 160..250)
    tri = np.array([[780, 155], [730, 245], [830, 245]], dtype=np.int32)
    cv2.fillPoly(img, [tri], (20, 210, 240))
    cv2.polylines(img, [tri], True, (25, 25, 215), 6)

    boxes = loc.locate(img)
    assert len(boxes) == 3, f"Kỳ vọng 3 biển báo, nhận được {len(boxes)}: {boxes}"
    assert "combined_vis" in loc.last_debug_masks

    # Kiểm tra mỗi vùng thật đều có ít nhất 1 BBox khớp với IoU >= 0.5
    gt_boxes = [
        (155, 155, 245, 245),
        (455, 155, 545, 245),
        (730, 155, 830, 245),
    ]
    for gt in gt_boxes:
        best_iou = max(compute_iou(gt, (b.x1, b.y1, b.x2, b.y2)) for b in boxes)
        assert best_iou >= 0.50, f"IoU quá thấp ({best_iou:.2f}) cho GT {gt}"


def test_pipeline_with_hsv_localizer_and_real_mobilenetv2() -> None:
    cfg = load_config("configs/config.yaml")
    pipe = TrafficSignPipeline(
        config=cfg,
        localizer_name="hsv_contour",
        classifier_name="mobilenetv2",
    )
    img = np.full((540, 960, 3), 130, dtype=np.uint8)
    cv2.circle(img, (480, 220), 50, (30, 30, 225), -1)
    cv2.rectangle(img, (445, 210), (515, 230), (250, 250, 250), -1)

    res = pipe.process_frame(img, return_intermediates=False)
    assert len(res.boxes) == 1
    assert len(res.predictions) == 1
    assert res.predictions[0].label_id == 2  # Cấm đi ngược chiều!
    assert res.timings_ms["total_ms"] < 500.0
