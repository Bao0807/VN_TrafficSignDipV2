"""
Kiểm thử nhanh bộ định vị `YoloLocalizer` (YOLOv8n 1 lớp `traffic_sign`) & hàm hình học:
  - `compute_iou`, `nms_boxes`
  - `letterbox_image` (bảo toàn tỷ lệ 16:9 -> 640×640)
  - `decode_yolov8_output` (giải mã đầu ra `(1, 5, 8400)`, lọc ngưỡng, nới biên +12%, NMS)
  - `YoloLocalizer` ghép vào `TrafficSignPipeline` với MobileNetV2 thật
  - Tự động chạy suy luận ONNX thật nếu `weights/yolo_sign_localizer.onnx` đã tồn tại
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import cv2
import numpy as np
import pytest

from src.localizers.geometry import compute_iou, nms_boxes
from src.localizers.yolo_localizer import YoloLocalizer, decode_yolov8_output, letterbox_image
from src.pipeline import BBox, TrafficSignPipeline
from src.utils import load_classes, load_config, resolve_path


def test_compute_iou_and_nms_boxes() -> None:
    assert compute_iou((10, 10, 50, 50), (10, 10, 50, 50)) == pytest.approx(1.0)
    assert compute_iou((0, 0, 20, 20), (30, 30, 50, 50)) == pytest.approx(0.0)
    assert compute_iou((0, 0, 20, 20), (10, 0, 30, 20)) == pytest.approx(1.0 / 3.0, rel=1e-3)

    boxes = [
        BBox(100, 100, 200, 200, score=0.92),
        BBox(104, 102, 204, 202, score=0.75),  # trùng mạnh với hộp 1 -> phải bị loại
        BBox(400, 120, 480, 200, score=0.81),  # tách biệt -> giữ lại
    ]
    kept = nms_boxes(boxes, iou_threshold=0.45, max_boxes=10)
    assert len(kept) == 2
    assert kept[0].score == pytest.approx(0.92)
    assert kept[1].score == pytest.approx(0.81)


def test_letterbox_and_decode_yolov8_output() -> None:
    # Ảnh đường phố tỷ lệ 16:9 (960x540) -> letterbox 640x640 (ratio = 640/960 = 2/3, pad_top = 140)
    img = np.zeros((540, 960, 3), dtype=np.uint8)
    padded, ratio, pad_left, pad_top = letterbox_image(img, new_shape=640)
    assert padded.shape == (640, 640, 3)
    assert ratio == pytest.approx(640.0 / 960.0, rel=1e-3)
    assert pad_left == pytest.approx(0.0)
    assert pad_top == pytest.approx(140.0, abs=1.0)

    # Tạo đầu ra giả lập YOLOv8n 1 lớp shape (1, 5, 8400)
    # Biển nằm tại tâm (420, 190), rộng 104, cao 104 trên ảnh gốc -> trên letterbox: cx=280, cy=266.67, w=69.33, h=69.33
    raw = np.zeros((1, 5, 8400), dtype=np.float32)
    raw[0, :, 0] = [420 * ratio + pad_left, 190 * ratio + pad_top, 104 * ratio, 104 * ratio, 0.91]
    raw[0, :, 1] = [422 * ratio + pad_left, 192 * ratio + pad_top, 100 * ratio, 100 * ratio, 0.72]  # trùng -> NMS loại
    raw[0, :, 2] = [100.0, 200.0, 40.0, 40.0, 0.15]  # dưới ngưỡng 0.35 -> bị loại

    boxes = decode_yolov8_output(
        raw_output=raw,
        orig_w=960,
        orig_h=540,
        ratio=ratio,
        pad_left=pad_left,
        pad_top=pad_top,
        conf_threshold=0.35,
        nms_iou_threshold=0.45,
        padding_ratio=0.12,
    )
    assert len(boxes) == 1
    b = boxes[0]
    assert b.score == pytest.approx(0.91, abs=1e-3)
    # Tọa độ nới biên +12% quanh [368..472, 138..242]
    assert 345 <= b.x1 <= 368
    assert 472 <= b.x2 <= 495


def test_yolo_localizer_missing_weights_message(tmp_path) -> None:
    missing = tmp_path / "missing_yolo.onnx"
    with pytest.raises(FileNotFoundError, match="07_train_yolo_localizer.ipynb"):
        YoloLocalizer(weights_path=missing)


def test_pipeline_with_yolo_localizer_and_real_mobilenetv2() -> None:
    cfg = load_config("configs/config.yaml")
    classes_map = load_classes(cfg["paths"]["classes_file"])
    w_mob = resolve_path(cfg["models"]["mobilenetv2"]["weights_path"])
    if not w_mob.exists():
        return

    # Vẽ biển "Cấm đi ngược chiều" trên nền xám 960x540
    scene = np.full((540, 960, 3), (175, 170, 165), dtype=np.uint8)
    cv2.circle(scene, (420, 190), 52, (25, 25, 225), -1)
    cv2.rectangle(scene, (382, 178), (458, 202), (245, 245, 245), -1)

    # Dùng forward giả lập chuẩn shape (1, 5, 8400) để test luồng đầy đủ ngay cả trước khi có weights ONNX
    _, ratio, pad_left, pad_top = letterbox_image(scene, new_shape=640)

    def _fake_forward(blob: np.ndarray) -> np.ndarray:
        assert blob.shape == (1, 3, 640, 640)
        out = np.zeros((1, 5, 8400), dtype=np.float32)
        out[0, :, 0] = [420 * ratio + pad_left, 190 * ratio + pad_top, 104 * ratio, 104 * ratio, 0.94]
        return out

    loc = YoloLocalizer(params=cfg["localizers"]["yolo"], _custom_forward=_fake_forward)
    pipe = TrafficSignPipeline(
        config=cfg,
        localizer_name="yolo",
        localizer=loc,
        classifier_name="mobilenetv2",
        classes_map=classes_map,
    )
    res = pipe.process_frame(scene, return_intermediates=False)
    assert len(res.boxes) == 1
    assert len(res.predictions) == 1
    assert res.predictions[0].confidence > 0.50

    # Nếu tệp trọng số ONNX thật đã có trên đĩa -> kiểm thử luôn suy luận ONNX thật!
    w_yolo = resolve_path(cfg["localizers"]["yolo"]["weights_path"])
    if w_yolo.exists():
        real_loc = YoloLocalizer(params=cfg["localizers"]["yolo"])
        real_boxes = real_loc.locate(scene)
        assert isinstance(real_boxes, list)
