"""
Nghiên cứu triệt tiêu (Ablation Study) và So sánh Bản mặc định vs Cải tiến.

Đánh giá thống nhất trên tập TEST độc lập đối với các biến thể đã huấn luyện:
  - ResNet50: Bản mặc định (Baseline GĐ1, không CLAHE/Aug) vs Bản cải tiến đầy đủ (2GĐ)
    [+ tùy chọn bỏ Fine-tune GĐ2 nếu có checkpoint stage1]
  - MobileNetV2:
      1. Cải tiến đầy đủ (Bilateral + CLAHE + Safe Aug + Class Weight + Fine-tune 2GĐ)
      2. Bỏ CLAHE (`mobilenetv2_no_clahe.keras`, đánh giá khi tắt CLAHE)
      3. Bỏ Augmentation (`mobilenetv2_no_aug.keras`)
      4. Bỏ Fine-tune giai đoạn 2 (`mobilenetv2_stage1_only.keras`)
      5. Bản mặc định gốc (`mobilenetv2_baseline.keras`, bỏ toàn bộ cải tiến)

Xuất `reports/tables/table_5_5_ablation_and_improvements.csv` và
`reports/figures/fig_5_9_ablation_chart.png`.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.evaluation.evaluate import predict_dataset_batch
from src.pipeline import create_classifier
from src.utils import load_classes, load_config, read_image_bgr, resolve_path


def _plot_ablation_chart(df_ab: pd.DataFrame, save_path: Path) -> None:
    """Hình 5.9: Biểu đồ so sánh hiệu năng (Accuracy & F1-Macro) qua các cấu hình Ablation & Cải tiến."""
    fig, ax = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(df_ab))
    w = 0.35

    b1 = ax.bar(x - w / 2, df_ab["accuracy_pct"], w, label="Test Accuracy (%)", color="#1f77b4")
    b2 = ax.bar(x + w / 2, df_ab["f1_macro_pct"], w, label="Test F1-Macro (%)", color="#ff7f0e")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.8,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(df_ab["experiment_label"], rotation=20, ha="right", fontsize=8.8)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Phần trăm (%)")
    ax.set_title(
        "Nghiên cứu triệt tiêu (Ablation) và So sánh Bản mặc định vs Bản cải tiến (tập Test)",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_ablation_evaluation(
    config_path: str | Path = "configs/config.yaml",
    processed_dir: str | Path | None = None,
    weights_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Chạy đánh giá trên tập TEST cho toàn bộ biến thể Ablation & Cải tiến có file `.keras`."""
    cfg = load_config(config_path)
    classes_map = load_classes(cfg["paths"]["classes_file"])

    proc_dir = resolve_path(
        processed_dir if processed_dir is not None else cfg["paths"]["processed_dir"]
    )
    w_dir = resolve_path(weights_dir if weights_dir is not None else cfg["paths"]["weights_dir"])
    tables_dir = resolve_path(cfg["paths"]["tables_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df_meta = pd.read_csv(proc_dir / "metadata.csv")
    df_test = df_meta[df_meta["split"] == "test"].reset_index(drop=True)
    test_images = [read_image_bgr(proc_dir / str(rel)) for rel in df_test["crop_relpath"].tolist()]
    y_true = df_test["class_id"].astype(int).to_numpy()

    # Danh sách đầy đủ các cấu hình cần đối chiếu (chỉ chạy file nào tồn tại)
    candidates = [
        # --- So sánh Bản mặc định vs Cải tiến cho M2 ResNet50 ---
        ("resnet50", "M2 ResNet50 — Cải tiến đầy đủ (2GĐ)", w_dir / "resnet50_best.keras", True, True),
        ("resnet50", "M2 ResNet50 — Bỏ Fine-tune GĐ2", w_dir / "resnet50_stage1_only.keras", True, True),
        ("resnet50", "M2 ResNet50 — Mặc định (Baseline)", w_dir / "resnet50_baseline.keras", False, False),
        # --- Ablation & So sánh Cải tiến cho M3 MobileNetV2 ---
        ("mobilenetv2", "M3 MobileNetV2 — Cải tiến đầy đủ (2GĐ)", w_dir / "mobilenetv2_best.keras", True, True),
        ("mobilenetv2", "M3 MobileNetV2 — Bỏ CLAHE", w_dir / "mobilenetv2_no_clahe.keras", True, False),
        ("mobilenetv2", "M3 MobileNetV2 — Bỏ Augmentation", w_dir / "mobilenetv2_no_aug.keras", True, True),
        ("mobilenetv2", "M3 MobileNetV2 — Bỏ Fine-tune GĐ2", w_dir / "mobilenetv2_stage1_only.keras", True, True),
        ("mobilenetv2", "M3 MobileNetV2 — Mặc định (Baseline)", w_dir / "mobilenetv2_baseline.keras", False, False),
    ]

    rows: list[dict[str, Any]] = []
    full_acc_by_model: dict[str, float] = {}

    for m_name, exp_label, w_path, denoise_en, clahe_en in candidates:
        if not w_path.exists():
            print(f"[Ablation - Bỏ qua] Không thấy tệp trọng số: {w_path}")
            continue

        cfg_e = deepcopy(cfg)
        cfg_e["preprocessing"]["denoise"]["enabled"] = denoise_en
        cfg_e["preprocessing"]["contrast"]["enabled"] = clahe_en
        cfg_e["models"][m_name]["weights_path"] = str(w_path)

        clf = create_classifier(cfg_e, classes_map, classifier_name=m_name)
        y_pred, _ = predict_dataset_batch(m_name, clf, test_images, cfg_e)

        acc = round(float(accuracy_score(y_true, y_pred)) * 100.0, 2)
        f1_mac = round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)) * 100.0, 2)
        f1_w = round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)) * 100.0, 2)

        if "Cải tiến đầy đủ" in exp_label:
            full_acc_by_model[m_name] = acc

        delta = round(acc - full_acc_by_model.get(m_name, acc), 2)
        rows.append(
            {
                "model_key": m_name,
                "experiment_label": exp_label,
                "weights_file": w_path.name,
                "denoise_enabled": denoise_en,
                "clahe_enabled": clahe_en,
                "accuracy_pct": acc,
                "delta_vs_full_pct": delta,
                "f1_macro_pct": f1_mac,
                "f1_weighted_pct": f1_w,
            }
        )
        print(
            f"  - {exp_label:42s} | Test Acc={acc:6.2f}% (Δ={delta:+6.2f}%) | "
            f"F1-macro={f1_mac:6.2f}% | F1-weighted={f1_w:6.2f}%"
        )

    df_ab = pd.DataFrame(rows)
    if not df_ab.empty:
        df_ab.to_csv(
            tables_dir / "table_5_5_ablation_and_improvements.csv",
            index=False,
            encoding="utf-8-sig",
        )
        _plot_ablation_chart(df_ab, figures_dir / "fig_5_9_ablation_chart.png")
    return df_ab
