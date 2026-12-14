"""Kiểm thử nhanh cho Grad-CAM và các phép biến đổi độ bền vững (Robustness)."""

from __future__ import annotations

import numpy as np

from src.classifiers.mobilenetv2 import build_mobilenetv2_model
from src.evaluation.gradcam import compute_gradcam_heatmap, overlay_gradcam_on_image
from src.evaluation.robustness import (
    apply_brightness,
    apply_downscale,
    apply_gaussian_blur,
    apply_gaussian_noise,
    apply_rotation,
)


def test_gradcam_on_mobilenetv2() -> None:
    model = build_mobilenetv2_model(num_classes=52, input_shape=(224, 224, 3), weights=None)
    img_proc = np.random.uniform(-1.0, 1.0, size=(224, 224, 3)).astype(np.float32)

    heatmap = compute_gradcam_heatmap(model, img_proc, last_conv_layer_name="out_relu", class_index=2)
    assert heatmap.ndim == 2
    assert heatmap.shape == (7, 7)
    assert float(heatmap.min()) >= 0.0 and float(heatmap.max()) <= 1.0 + 1e-5

    img_bgr = np.random.randint(0, 255, size=(224, 224, 3), dtype=np.uint8)
    blended = overlay_gradcam_on_image(img_bgr, heatmap, alpha=0.45)
    assert blended.shape == img_bgr.shape
    assert blended.dtype == np.uint8


def test_all_five_robustness_perturbations() -> None:
    rng = np.random.default_rng(42)
    img = np.random.randint(30, 220, size=(64, 64, 3), dtype=np.uint8)

    for out in (
        apply_brightness(img, 0.6),
        apply_gaussian_noise(img, 15.0, rng),
        apply_gaussian_blur(img, 5),
        apply_rotation(img, 15.0),
        apply_downscale(img, 0.5),
    ):
        assert out.shape == img.shape
        assert out.dtype == np.uint8
