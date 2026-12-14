"""Kiểm thử nhanh động cơ Camera giả lập: TemporalTracker, vẽ nhãn tiếng Việt và CameraFrameProcessor."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import cv2
import numpy as np

from src.camera import CameraFrameProcessor, TemporalTracker, annotate_frame, build_test_simulation_catalog
from src.pipeline import BBox, Prediction
from src.utils import load_classes, load_config, resolve_path


def _make_pred(label_id: int = 1, name: str = "Cấm đi ngược chiều", conf: float = 0.95) -> Prediction:
    return Prediction(
        label_id=label_id,
        label_name=name,
        group_name="Biển báo cấm",
        confidence=conf,
        top_k=[{"label_id": label_id, "label_name": name, "confidence": conf}],
        is_uncertain=False,
    )


def test_temporal_tracker_filters_single_frame_noise_and_confirms_persistent_sign():
    tracker = TemporalTracker(min_hits=2, iou_threshold=0.30, max_age=2)
    sign_box = BBox(100, 100, 200, 200, score=0.9)
    noise_box = BBox(600, 300, 660, 360, score=0.8)

    # Khung 1: có cả biển thật và nhiễu tức thời -> chưa xác nhận biển nào (min_hits=2)
    out1 = tracker.update([(sign_box, _make_pred(1)), (noise_box, _make_pred(10, "Cấm rẽ trái"))])
    assert out1 == []

    # Khung 2: chỉ biển thật còn xuất hiện hơi lệch nhẹ, nhiễu biến mất -> chỉ biển thật được xác nhận
    shifted_sign = BBox(105, 102, 205, 202, score=0.92)
    out2 = tracker.update([(shifted_sign, _make_pred(1))])
    assert len(out2) == 1
    bbox2, pred2, tid2 = out2[0]
    assert pred2.label_id == 1
    assert tid2 == 1
    assert 100 <= bbox2.x1 <= 106

    # Reset xóa sạch trạng thái
    tracker.reset()
    assert tracker.update([(sign_box, _make_pred(1))]) == []


def test_annotate_frame_renders_vietnamese_and_gt_boxes():
    canvas = np.full((360, 640, 3), 180, dtype=np.uint8)
    dets = [(BBox(120, 80, 220, 180, score=0.95), _make_pred(1, "Cấm đi ngược chiều", 0.98), 1)]
    gts = [{"class_id": 1, "x1": 118, "y1": 78, "x2": 222, "y2": 182}]

    annotated = annotate_frame(
        frame_bgr=canvas,
        detections=dets,
        fps=32.5,
        raw_candidates_count=3,
        gt_boxes=gts,
        draw_hud=True,
    )
    assert annotated.shape == canvas.shape
    assert annotated.dtype == np.uint8
    assert not np.array_equal(annotated, canvas)


def test_camera_frame_processor_and_simulation_catalog():
    cfg = load_config("configs/config.yaml")
    classes_map = load_classes(cfg["paths"]["classes_file"])

    # Tạo ảnh đường phố giả lập có biển tròn đỏ gạch trắng (Cấm đi ngược chiều)
    scene = np.full((540, 960, 3), (175, 170, 165), dtype=np.uint8)
    cv2.circle(scene, (420, 190), 52, (25, 25, 225), -1)
    cv2.rectangle(scene, (382, 178), (458, 202), (245, 245, 245), -1)

    w_path = resolve_path(cfg["models"]["mobilenetv2"]["weights_path"])
    if w_path.exists():
        proc = CameraFrameProcessor(
            config=cfg,
            classes_map=classes_map,
            classifier_name="mobilenetv2",
            confidence_threshold=0.50,
        )
        # Không bật tracker: nhận ngay ở khung 1
        res_single = proc.process_bgr(scene, use_tracker=False, draw_hud=True)
        assert res_single.raw_boxes_count >= 1
        assert len(res_single.detections) >= 1
        assert res_single.hsv_mask_bgr is not None
        assert res_single.fps > 0

        # Bật tracker (min_hits=2): khung 1 tích lũy, khung 2 xác nhận
        proc.reset_tracker()
        r1 = proc.process_bgr(scene, use_tracker=True)
        r2 = proc.process_bgr(scene, use_tracker=True)
        assert len(r1.detections) == 0
        assert len(r2.detections) >= 1

    # Kiểm tra danh mục giả lập trên tập Test (nếu có data/raw)
    if resolve_path(cfg["paths"]["raw_dir"]).exists():
        catalog = build_test_simulation_catalog(cfg, max_frames=20)
        assert len(catalog) > 0
        assert Path(catalog[0]["img_path"]).exists()
        assert len(catalog[0]["gt_boxes"]) >= 1
