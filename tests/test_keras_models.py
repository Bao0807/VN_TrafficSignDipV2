"""
Kiểm thử nhanh cho M2 (ResNet50) và M3 (MobileNetV2) mà KHÔNG cần tải weights ImageNet:
- Khởi tạo kiến trúc chuẩn (`weights=None`) với đầu phân loại GAP -> Dropout -> Dense(52)
- Xác minh tầng tích chập cuối phục vụ Grad-CAM (`conv5_block3_out` và `out_relu`) tồn tại ở top-level
- Xác minh đóng băng GĐ1 và mở khóa GĐ2 (không mở khóa BatchNormalization)
- Xác minh lưu/nạp định dạng `.keras` và suy luận qua `TrafficSignPipeline.process_frame`
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

from src.classifiers.mobilenetv2 import MobileNetV2Classifier, build_mobilenetv2_model
from src.classifiers.resnet50 import ResNet50Classifier, build_resnet50_model
from src.pipeline import TrafficSignPipeline
from src.training.train_keras import _unfreeze_last_backbone_layers
from src.utils import load_classes, load_config


@pytest.mark.parametrize(
    "model_name,builder,clf_cls,expected_conv_layer",
    [
        ("resnet50", build_resnet50_model, ResNet50Classifier, "conv5_block3_out"),
        ("mobilenetv2", build_mobilenetv2_model, MobileNetV2Classifier, "out_relu"),
    ],
)
def test_keras_model_build_unfreeze_save_and_pipeline(
    tmp_path: Path,
    model_name: str,
    builder,
    clf_cls,
    expected_conv_layer: str,
) -> None:
    cfg = load_config("configs/config.yaml")
    classes_map = load_classes("configs/classes.json")
    num_classes = len(classes_map)

    # Dùng kích thước nhỏ hơn (128×128) hoặc 224×224 tùy builder; ở đây kiểm đúng 224×224
    model = builder(num_classes=num_classes, input_shape=(224, 224, 3), dropout_rate=0.3, weights=None)
    assert model.output_shape == (None, num_classes)

    # Xác minh tầng tích chập cuối dùng cho Grad-CAM nằm trực tiếp ở top-level
    conv_layer = model.get_layer(expected_conv_layer)
    assert len(conv_layer.output.shape) == 4

    # Xác minh GĐ1: chỉ 3 tầng đầu phân loại có trainable=True
    head_names = {"head_gap", "head_dropout", "head_predictions"}
    for layer in model.layers:
        if layer.name in head_names:
            assert layer.trainable is True
        else:
            assert layer.trainable is False

    # Xác minh GĐ2: mở khóa các tầng cuối NHƯNG vẫn giữ BatchNormalization đóng băng
    n_unfrozen = _unfreeze_last_backbone_layers(model, unfreeze_last_n=30)
    assert n_unfrozen > 0
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            assert layer.trainable is False

    # Lưu định dạng `.keras` và nạp lại qua Classifier + TrafficSignPipeline
    save_path = tmp_path / f"{model_name}_test.keras"
    model.save(str(save_path))

    clf = clf_cls(config=cfg, classes_map=classes_map, weights_path=save_path)
    pipe = TrafficSignPipeline(
        config=cfg,
        classifier_name=model_name,
        classifier=clf,
        classes_map=classes_map,
    )
    img_bgr = np.random.randint(0, 255, size=(120, 120, 3), dtype=np.uint8)
    result = pipe.process_frame(img_bgr, return_intermediates=True)
    assert len(result.predictions) == 1
    pred = result.predictions[0]
    assert 0 <= pred.label_id < num_classes
    assert 0.0 <= pred.confidence <= 1.0
    assert len(pred.top_k) == 3
