"""
Kiểm thử nhanh cho khung kiến trúc Giai đoạn 0:
- Đọc cấu hình từ configs/config.yaml
- FullImageLocalizer trả về đúng BBox toàn ảnh
- Preprocessor trả về ảnh đúng kích thước và đủ các bước trung gian
- TrafficSignPipeline.process_frame hoạt động đầu cuối với một Classifier giả lập (Mock)
- Ngưỡng cảnh báo 'Không chắc chắn' (is_uncertain) hoạt động đúng theo config.yaml
"""

from __future__ import annotations

import numpy as np
import pytest

from src.localizers.full_image import FullImageLocalizer
from src.pipeline import (
    BaseClassifier,
    BBox,
    PipelineResult,
    Prediction,
    TrafficSignPipeline,
    create_localizer,
)
from src.preprocessing import Preprocessor
from src.utils import load_config


class DummyClassifier(BaseClassifier):
    """Bộ phân loại giả lập dùng để kiểm thử luồng pipeline khi chưa có trọng số."""

    def __init__(self, confidence: float = 0.92) -> None:
        self.confidence = confidence

    def predict(self, img: np.ndarray) -> Prediction:
        return Prediction(
            label_id=0,
            label_name="Cấm đi ngược chiều",
            group_name="Biển báo cấm",
            confidence=self.confidence,
            top_k=[
                {
                    "label_id": 0,
                    "label_name": "Cấm đi ngược chiều",
                    "group_name": "Biển báo cấm",
                    "confidence": self.confidence,
                }
            ],
        )


def test_load_config_has_required_sections() -> None:
    cfg = load_config("configs/config.yaml")
    for key in ("project", "paths", "dataset", "pipeline", "preprocessing", "augmentation", "models"):
        assert key in cfg
    assert cfg["augmentation"]["horizontal_flip"] is False


def test_full_image_localizer() -> None:
    img = np.zeros((120, 180, 3), dtype=np.uint8)
    localizer = FullImageLocalizer()
    boxes = localizer.locate(img)
    assert len(boxes) == 1
    assert boxes[0] == BBox(x1=0, y1=0, x2=180, y2=120, score=1.0)
    cropped = boxes[0].crop(img)
    assert cropped.shape == (120, 180, 3)


def test_create_localizer_via_config() -> None:
    cfg = load_config("configs/config.yaml")
    loc = create_localizer(cfg, "full_image")
    assert isinstance(loc, FullImageLocalizer)
    with pytest.raises(ValueError):
        create_localizer(cfg, "hsv_contour")
    with pytest.raises(ValueError):
        create_localizer(cfg, "unknown_localizer")


@pytest.mark.parametrize("model_type,expected_hw", [
    ("hog_svm", (64, 64)),
    ("resnet50", (224, 224)),
    ("mobilenetv2", (224, 224)),
])
def test_preprocessor_shapes_and_steps(model_type: str, expected_hw: tuple[int, int]) -> None:
    cfg = load_config("configs/config.yaml")
    pre = Preprocessor(config=cfg, model_type=model_type)
    img = np.random.randint(0, 255, size=(100, 110, 3), dtype=np.uint8)

    output, steps = pre.process(img, return_steps=True)
    assert output.shape[:2] == expected_hw
    assert output.shape[2] == 3
    for step_name in ("original", "denoised", "enhanced", "resized", "normalized"):
        assert step_name in steps
        assert steps[step_name].dtype == np.uint8


def test_pipeline_process_frame_and_uncertainty() -> None:
    cfg = load_config("configs/config.yaml")
    cfg["pipeline"]["confidence_threshold"] = 0.60

    img = np.random.randint(0, 255, size=(150, 150, 3), dtype=np.uint8)

    # Trường hợp tin cậy cao (>= 0.60)
    pipe_high = TrafficSignPipeline(
        config=cfg,
        classifier_name="mobilenetv2",
        classifier=DummyClassifier(confidence=0.88),
        classes_map={},
    )
    res_high = pipe_high.process_frame(img, return_intermediates=True)
    assert isinstance(res_high, PipelineResult)
    assert len(res_high.boxes) == 1
    assert len(res_high.predictions) == 1
    assert res_high.predictions[0].is_uncertain is False
    assert "original" in res_high.intermediate_images[0]
    assert res_high.timings_ms["total_ms"] >= 0.0

    # Trường hợp tin cậy thấp (< 0.60) -> bật cảnh báo không chắc chắn
    pipe_low = TrafficSignPipeline(
        config=cfg,
        classifier_name="hog_svm",
        classifier=DummyClassifier(confidence=0.35),
        classes_map={},
    )
    res_low = pipe_low.process_frame(img, return_intermediates=False)
    assert res_low.predictions[0].is_uncertain is True
    assert res_low.intermediate_images[0] == {}
