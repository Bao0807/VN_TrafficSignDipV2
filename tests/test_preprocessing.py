"""
Kiểm thử toàn diện cho Giai đoạn 2:
- Tất cả phương pháp khử nhiễu (none, gaussian, median, bilateral) trong `src/preprocessing.py`
- Tất cả phương pháp tăng tương phản (none, hist_eq, clahe trên LAB, YCrCb, HSV)
- Chuẩn hóa đầu vào khớp từng mô hình (hog_svm, resnet50, mobilenetv2)
- Xuất đầy đủ 3 hình minh họa tiền xử lý (`fig_2_1`, `fig_2_2`, `fig_2_3`)
- Augmentation an toàn trong `src/data/augment.py`: CHẶN CỨNG `horizontal_flip=True`,
  kiểm tra oversampling lớp thiểu số và xuất `fig_2_4`.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from src.data.augment import (
    TrafficSignAugmenter,
    build_oversampled_train_indices,
    export_augmentation_report_figure,
)
from src.preprocessing import Preprocessor, export_preprocessing_report_figures
from src.utils import load_config


@pytest.mark.parametrize("method", ["none", "gaussian", "median", "bilateral"])
def test_all_denoise_methods(method: str) -> None:
    cfg = deepcopy(load_config("configs/config.yaml"))
    cfg["preprocessing"]["denoise"]["enabled"] = True
    cfg["preprocessing"]["denoise"]["method"] = method
    pre = Preprocessor(cfg, model_type="mobilenetv2")

    img = np.random.randint(0, 255, size=(64, 64, 3), dtype=np.uint8)
    out = pre.apply_denoise(img)
    assert out.shape == img.shape
    assert out.dtype == np.uint8


@pytest.mark.parametrize("method", ["none", "hist_eq", "clahe"])
@pytest.mark.parametrize("color_space", ["LAB", "YCrCb", "HSV"])
def test_all_contrast_methods_and_color_spaces(method: str, color_space: str) -> None:
    cfg = deepcopy(load_config("configs/config.yaml"))
    cfg["preprocessing"]["contrast"]["enabled"] = True
    cfg["preprocessing"]["contrast"]["method"] = method
    cfg["preprocessing"]["contrast"]["color_space"] = color_space
    pre = Preprocessor(cfg, model_type="resnet50")

    img = np.random.randint(20, 120, size=(64, 64, 3), dtype=np.uint8)
    out = pre.apply_contrast(img)
    assert out.shape == img.shape
    assert out.dtype == np.uint8


def test_normalize_ranges_match_official_models() -> None:
    cfg = load_config("configs/config.yaml")
    img = np.full((64, 64, 3), 255, dtype=np.uint8)

    # HOG+SVM -> [0, 1]
    out_hog, _ = Preprocessor(cfg, "hog_svm").process(img, return_steps=False)
    assert out_hog.dtype == np.float32
    assert np.isclose(out_hog.min(), 1.0, atol=1e-4) and np.isclose(out_hog.max(), 1.0, atol=1e-4)

    # MobileNetV2 -> [-1, 1]
    out_mob, _ = Preprocessor(cfg, "mobilenetv2").process(img, return_steps=False)
    assert out_mob.dtype == np.float32
    assert out_mob.min() >= -1.01 and out_mob.max() <= 1.01

    # ResNet50 -> Caffe mean subtraction (255 - ImageNet mean ~ 131..151)
    out_res, _ = Preprocessor(cfg, "resnet50").process(img, return_steps=False)
    assert out_res.dtype == np.float32
    assert out_res.max() > 100.0


def test_augmenter_forbids_horizontal_flip() -> None:
    with pytest.raises(ValueError, match="horizontal_flip"):
        TrafficSignAugmenter({"enabled": True, "horizontal_flip": True})


def test_augmenter_and_oversampling(tmp_path: Path) -> None:
    cfg = load_config("configs/config.yaml")
    aug = TrafficSignAugmenter(cfg["augmentation"], seed=42)
    img = np.random.randint(0, 255, size=(80, 80, 3), dtype=np.uint8)
    aug_img = aug(img)
    assert aug_img.shape == img.shape
    assert aug_img.dtype == np.uint8

    # Kiểm tra oversampling lớp thiểu số: lớp 44 có 1 mẫu -> nâng lên 30 mẫu
    labels = [44] + [51] * 3 + [10] * 50
    indices, is_extra = build_oversampled_train_indices(labels, min_per_class=30, seed=42)
    assert len(indices) == 30 + 30 + 50
    assert sum(is_extra) == (30 - 1) + (30 - 3)

    # Kiểm tra xuất toàn bộ 4 hình minh họa (fig_2_1 .. fig_2_4)
    figs = export_preprocessing_report_figures(img, cfg, tmp_path / "figs")
    assert all(p.exists() for p in figs.values())
    p4 = export_augmentation_report_figure(img, cfg["augmentation"], tmp_path / "figs" / "fig_2_4.png")
    assert p4.exists()
