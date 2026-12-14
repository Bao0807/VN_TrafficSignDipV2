"""
Kiểm thử độ bền vững (Robustness Testing) cho M1, M2, M3 trên tập TEST
dưới 5 nhóm nhiễu / điều kiện thực tế đường phố Việt Nam:
  1. Thay đổi độ sáng (ngược sáng, tối, chói nắng)
  2. Thêm nhiễu Gaussian (camera thiếu sáng / cảm biến yếu)
  3. Làm mờ Gaussian (rung lắc xe máy/ô tô)
  4. Xoay góc (biển bị nghiêng / góc chụp chéo)
  5. Giảm độ phân giải (chụp từ khoảng cách xa)

Xuất bảng CSV (`reports/tables/table_5_4_robustness.csv`) và biểu đồ đường 5 biểu đồ con
(`reports/figures/fig_5_7_robustness_curves.png`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from src.evaluation.evaluate import predict_dataset_batch
from src.pipeline import create_classifier
from src.utils import load_classes, load_config, read_image_bgr, resolve_path


def apply_brightness(img_bgr: np.ndarray, factor: float) -> np.ndarray:
    """Thay đổi độ sáng bằng cách nhân hệ số `factor` và kẹp [0, 255]."""
    return np.clip(img_bgr.astype(np.float32) * float(factor), 0, 255).astype(np.uint8)


def apply_gaussian_noise(img_bgr: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Thêm nhiễu Gaussian độ lệch chuẩn `sigma`."""
    if sigma <= 0:
        return img_bgr
    noise = rng.normal(0.0, float(sigma), size=img_bgr.shape)
    return np.clip(img_bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def apply_gaussian_blur(img_bgr: np.ndarray, ksize: int) -> np.ndarray:
    """Làm mờ bằng Gaussian kernel kích thước `ksize × ksize`."""
    k = int(ksize)
    if k <= 1:
        return img_bgr
    if k % 2 == 0:
        k += 1
    return cv2.GaussianBlur(img_bgr, (k, k), 0)


def apply_rotation(img_bgr: np.ndarray, angle_deg: float) -> np.ndarray:
    """Xoay ảnh một góc `angle_deg` quanh tâm với biên BORDER_REPLICATE."""
    if abs(angle_deg) < 1e-6:
        return img_bgr
    h, w = img_bgr.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(angle_deg), 1.0)
    return cv2.warpAffine(img_bgr, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def apply_downscale(img_bgr: np.ndarray, scale: float) -> np.ndarray:
    """Giảm độ phân giải theo hệ số `scale` rồi phóng lại kích thước cũ để mô phỏng chụp từ xa."""
    if scale >= 0.999:
        return img_bgr
    h, w = img_bgr.shape[:2]
    nw = max(4, int(round(w * scale)))
    nh = max(4, int(round(h * scale)))
    small = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def _plot_robustness_curves(df_rob: pd.DataFrame, save_path: Path) -> None:
    """Hình 5.7: Biểu đồ Accuracy theo từng mức độ biến đổi của 5 phép kiểm thử độ bền vững."""
    perturb_meta = [
        ("brightness", "Thay đổi độ sáng", "Hệ số độ sáng"),
        ("gaussian_noise", "Nhiễu Gaussian", "Độ lệch chuẩn σ"),
        ("blur", "Làm mờ (Gaussian Blur)", "Kích thước kernel (px)"),
        ("rotation", "Xoay góc", "Góc xoay (độ)"),
        ("downscale", "Giảm độ phân giải", "Tỷ lệ giữ lại (scale)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.0))
    axes_flat = axes.ravel()

    styles = {
        "M1: HOG + SVM": {"color": "#7f7f7f", "marker": "^", "linestyle": "--"},
        "M2: ResNet50": {"color": "#d62728", "marker": "s", "linestyle": "-"},
        "M3: MobileNetV2": {"color": "#1f77b4", "marker": "o", "linestyle": "-"},
    }

    for idx, (pkey, ptitle, xlabel) in enumerate(perturb_meta):
        ax = axes_flat[idx]
        sub = df_rob[df_rob["perturbation"] == pkey]
        for m_label, grp in sub.groupby("display_name", sort=False):
            grp_sorted = grp.sort_values("level")
            st = styles.get(str(m_label), {"marker": "o"})
            ax.plot(
                grp_sorted["level"],
                grp_sorted["accuracy_pct"],
                label=str(m_label),
                linewidth=2.0,
                markersize=5.5,
                **st,
            )
        ax.set_title(ptitle, fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.set_ylabel("Test Accuracy (%)", fontsize=9.5)
        ax.set_ylim(0, 105)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=8.5, loc="lower left")

    # Ẩn ô thứ 6 thừa
    axes_flat[5].axis("off")

    fig.suptitle(
        "Đánh giá độ bền vững (Robustness) của M1, M2, M3 dưới 5 điều kiện nhiễu thực tế",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_robustness_tests(
    config_path: str | Path = "configs/config.yaml",
    processed_dir: str | Path | None = None,
    weights_override: dict[str, str | Path] | None = None,
    model_names: list[str] | None = None,
) -> pd.DataFrame:
    """Chạy đầy đủ 5 phép kiểm thử độ bền vững trên tập TEST và xuất CSV + hình PNG."""
    cfg = load_config(config_path)
    classes_map = load_classes(cfg["paths"]["classes_file"])
    seed = int(cfg["project"].get("seed", 42))

    proc_dir = resolve_path(
        processed_dir if processed_dir is not None else cfg["paths"]["processed_dir"]
    )
    tables_dir = resolve_path(cfg["paths"]["tables_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df_meta = pd.read_csv(proc_dir / "metadata.csv")
    df_test = df_meta[df_meta["split"] == "test"].reset_index(drop=True)
    test_images = [read_image_bgr(proc_dir / str(rel)) for rel in df_test["crop_relpath"].tolist()]
    y_true = df_test["class_id"].astype(int).to_numpy()

    rob_cfg = cfg["evaluation"]["robustness"]
    display_map = {
        "hog_svm": "M1: HOG + SVM",
        "resnet50": "M2: ResNet50",
        "mobilenetv2": "M3: MobileNetV2",
    }
    target_models = model_names if model_names is not None else ["hog_svm", "resnet50", "mobilenetv2"]
    weights_override = weights_override or {}

    # Nạp các mô hình có sẵn trọng số
    classifiers: dict[str, tuple[Any, dict[str, Any]]] = {}
    for m_name in target_models:
        w_path = (
            Path(weights_override[m_name])
            if m_name in weights_override
            else resolve_path(cfg["models"][m_name]["weights_path"])
        )
        if not w_path.exists():
            print(f"[Robustness - Bỏ qua] Chưa có trọng số cho {m_name}: {w_path}")
            continue
        cfg_m = json.loads(json.dumps(cfg))
        cfg_m["models"][m_name]["weights_path"] = str(w_path)
        classifiers[m_name] = (create_classifier(cfg_m, classes_map, m_name), cfg_m)

    if not classifiers:
        raise RuntimeError("Không có mô hình nào để chạy kiểm thử độ bền vững!")

    scenarios = [
        ("brightness", rob_cfg["brightness_factors"], lambda im, lv, rng: apply_brightness(im, lv)),
        ("gaussian_noise", rob_cfg["gaussian_noise_sigmas"], lambda im, lv, rng: apply_gaussian_noise(im, lv, rng)),
        ("blur", rob_cfg["blur_kernels"], lambda im, lv, rng: apply_gaussian_blur(im, lv)),
        ("rotation", rob_cfg["rotation_angles"], lambda im, lv, rng: apply_rotation(im, lv)),
        ("downscale", rob_cfg["downscale_factors"], lambda im, lv, rng: apply_downscale(im, lv)),
    ]

    rows: list[dict[str, Any]] = []
    for pkey, levels, fn in scenarios:
        print(f"\n[Robustness] Đang kiểm thử phép biến đổi: {pkey} ({levels})...")
        for lv in levels:
            rng = np.random.default_rng(seed)
            perturbed = [fn(im, lv, rng) for im in test_images]
            for m_name, (clf, cfg_m) in classifiers.items():
                y_pred, _ = predict_dataset_batch(m_name, clf, perturbed, cfg_m)
                acc = round(float(accuracy_score(y_true, y_pred)) * 100.0, 2)
                rows.append(
                    {
                        "perturbation": pkey,
                        "level": float(lv),
                        "model_key": m_name,
                        "display_name": display_map.get(m_name, m_name),
                        "accuracy_pct": acc,
                    }
                )
                print(f"  - {pkey}={lv} | {display_map[m_name]}: Acc={acc:.2f}%")

    df_rob = pd.DataFrame(rows)
    df_rob.to_csv(tables_dir / "table_5_4_robustness.csv", index=False, encoding="utf-8-sig")
    _plot_robustness_curves(df_rob, figures_dir / "fig_5_7_robustness_curves.png")
    return df_rob
