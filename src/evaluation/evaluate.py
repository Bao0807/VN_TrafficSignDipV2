"""
Mô-đun đánh giá toàn diện các mô hình M1 (HOG+SVM), M2 (ResNet50), M3 (MobileNetV2)
trên tập TEST độc lập (độ đo phân loại, tốc độ CPU, ma trận nhầm lẫn và so sánh baseline).

Xuất đầy đủ bảng CSV và biểu đồ PNG vào `reports/tables/` và `reports/figures/`:
- Độ đo tổng hợp: Accuracy, Precision/Recall/F1 (macro & weighted), số tham số, dung lượng (MB),
  thời gian suy luận (ms/ảnh) và FPS.
- Classification report chi tiết từng lớp (`classification_report_<model>.csv`).
- Confusion Matrix chuẩn hóa cho toàn bộ 52 lớp và Confusion Matrix theo 4 nhóm biển QCVN 41:2019.
- Top-15 cặp lớp hay nhầm lẫn nhất (`table_5_3_top_confused_pairs.csv`).
- Lưới ảnh dự đoán ĐÚNG và SAI kèm phân tích kích thước/độ tin cậy (`fig_5_5_correct_wrong_predictions.png`).
- Biểu đồ đánh đổi Accuracy vs FPS & dung lượng mô hình (`fig_5_6_accuracy_fps_tradeoff.png`).
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import time
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.pipeline import BaseClassifier, create_classifier
from src.preprocessing import Preprocessor
from src.utils import load_classes, load_config, read_image_bgr, resolve_path

GROUP_ORDER = ["Biển báo cấm", "Biển báo nguy hiểm", "Biển hiệu lệnh", "Biển chỉ dẫn"]


def predict_dataset_batch(
    model_name: str,
    classifier: BaseClassifier,
    images_bgr: list[np.ndarray],
    config: dict[str, Any],
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Suy luận nhanh trên danh sách ảnh BGR (hỗ trợ batch prediction cho Keras M2/M3 và HOG+SVM M1).
    Trả về `(y_pred, y_conf)`.
    """
    pre = Preprocessor(config, model_type=model_name)
    m_name = model_name.strip().lower()

    if m_name in ("resnet50", "mobilenetv2") and hasattr(classifier, "model"):
        preds_all: list[int] = []
        confs_all: list[float] = []
        for start in range(0, len(images_bgr), batch_size):
            batch_imgs = images_bgr[start : start + batch_size]
            batch_x = np.asarray(
                [pre.process(im, return_steps=False)[0] for im in batch_imgs], dtype=np.float32
            )
            probs = classifier.model(batch_x, training=False).numpy()
            pred_ids = np.argmax(probs, axis=1)
            conf_vals = np.max(probs, axis=1)
            preds_all.extend(pred_ids.astype(int).tolist())
            confs_all.extend(conf_vals.astype(float).tolist())
        return np.asarray(preds_all, dtype=np.int64), np.asarray(confs_all, dtype=np.float32)

    if m_name == "hog_svm" and hasattr(classifier, "model"):
        from src.classifiers.hog_svm import extract_hog_features

        feats = np.asarray(
            [
                extract_hog_features(pre.process(im, return_steps=False)[0], classifier.hog_cfg)
                for im in images_bgr
            ],
            dtype=np.float32,
        )
        probs = classifier.model.predict_proba(feats)
        best_idx = np.argmax(probs, axis=1)
        pred_ids = classifier.class_ids[best_idx]
        conf_vals = np.max(probs, axis=1)
        return np.asarray(pred_ids, dtype=np.int64), np.asarray(conf_vals, dtype=np.float32)

    # Dự phòng tổng quát qua BaseClassifier.predict
    preds_all, confs_all = [], []
    for im in images_bgr:
        x_norm, _ = pre.process(im, return_steps=False)
        pred = classifier.predict(x_norm)
        preds_all.append(pred.label_id)
        confs_all.append(pred.confidence)
    return np.asarray(preds_all, dtype=np.int64), np.asarray(confs_all, dtype=np.float32)


def benchmark_single_image_speed(
    model_name: str,
    classifier: BaseClassifier,
    sample_images_bgr: list[np.ndarray],
    config: dict[str, Any],
    warmup: int = 5,
    runs: int = 50,
) -> dict[str, float]:
    """Đo thời gian xử lý trọn vẹn 1 ảnh (tiền xử lý + suy luận) và FPS thực tế."""
    pre = Preprocessor(config, model_type=model_name)
    n_imgs = len(sample_images_bgr)

    # Khởi động nóng (warmup) để loại bỏ độ trễ biên dịch đồ thị lần đầu
    for i in range(warmup):
        im = sample_images_bgr[i % n_imgs]
        x, _ = pre.process(im, return_steps=False)
        classifier.predict(x)

    t_pre_total = 0.0
    t_clf_total = 0.0
    for i in range(runs):
        im = sample_images_bgr[i % n_imgs]
        t0 = time.perf_counter()
        x, _ = pre.process(im, return_steps=False)
        t1 = time.perf_counter()
        classifier.predict(x)
        t2 = time.perf_counter()
        t_pre_total += (t1 - t0) * 1000.0
        t_clf_total += (t2 - t1) * 1000.0

    pre_ms = t_pre_total / runs
    clf_ms = t_clf_total / runs
    total_ms = pre_ms + clf_ms
    fps = 1000.0 / max(total_ms, 1e-6)
    return {
        "preprocess_ms": round(pre_ms, 2),
        "infer_ms": round(clf_ms, 2),
        "total_ms": round(total_ms, 2),
        "fps": round(fps, 2),
    }


def _get_model_size_and_params(
    model_name: str,
    classifier: BaseClassifier,
    config: dict[str, Any],
    weights_path: Path | None = None,
) -> tuple[int, float]:
    """Trả về `(num_params_or_sv, weights_size_mb)`."""
    w_path = (
        weights_path
        if weights_path is not None
        else resolve_path(config["models"][model_name]["weights_path"])
    )
    size_mb = round(w_path.stat().st_size / (1024 * 1024), 2) if w_path.exists() else 0.0
    if hasattr(classifier, "model") and hasattr(classifier.model, "count_params"):
        return int(classifier.model.count_params()), size_mb
    if model_name == "hog_svm" and hasattr(classifier, "model"):
        sv = classifier.model.named_steps["svm"].support_vectors_
        return int(sv.size), size_mb
    return 0, size_mb


def _plot_confusion_matrix_52(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
    model_title: str,
    save_path: Path,
) -> None:
    """Hình 5.3: Confusion matrix chuẩn hóa theo hàng cho 52 lớp."""
    labels = list(range(num_classes))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(15, 13))
    sns.heatmap(
        cm_norm,
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"label": "Tỷ lệ chuẩn hóa theo hàng (Recall)"},
        ax=ax,
    )
    ax.set_xlabel("Nhãn dự đoán (Class ID)", fontsize=11)
    ax.set_ylabel("Nhãn thực tế (Class ID)", fontsize=11)
    ax.set_title(
        f"Ma trận nhầm lẫn chuẩn hóa 52 lớp — {model_title} (tập Test)",
        fontsize=13,
        fontweight="bold",
    )
    plt.xticks(fontsize=7.5)
    plt.yticks(fontsize=7.5)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_group_confusion_matrices(
    results_by_model: dict[str, dict[str, Any]],
    classes_map: dict[int, dict[str, Any]],
    save_path: Path,
) -> None:
    """Hình 5.4: Ma trận nhầm lẫn theo 4 nhóm biển QCVN 41:2019 cho M1, M2, M3."""
    model_keys = list(results_by_model.keys())
    fig, axes = plt.subplots(1, len(model_keys), figsize=(6.0 * len(model_keys), 5.0))
    axes_list = np.atleast_1d(axes).ravel()
    short_groups = ["Cấm", "Nguy hiểm", "Hiệu lệnh", "Chỉ dẫn"]

    for ax, m_key in zip(axes_list, model_keys):
        res = results_by_model[m_key]
        y_t_g = [classes_map[int(c)]["group"] for c in res["y_true"]]
        y_p_g = [classes_map[int(c)]["group"] for c in res["y_pred"]]
        cm = confusion_matrix(y_t_g, y_p_g, labels=GROUP_ORDER)
        cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

        annot = np.array(
            [
                [f"{cm_norm[i, j]*100:.1f}%\n({cm[i, j]})" for j in range(len(GROUP_ORDER))]
                for i in range(len(GROUP_ORDER))
            ]
        )
        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="YlGnBu",
            vmin=0.0,
            vmax=1.0,
            xticklabels=short_groups,
            yticklabels=short_groups,
            cbar=False,
            ax=ax,
        )
        ax.set_title(f"{res['display_name']}\n(Acc lớp={res['metrics']['accuracy_pct']:.2f}%)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Nhóm dự đoán")
        ax.set_ylabel("Nhóm thực tế")

    fig.suptitle(
        "Ma trận nhầm lẫn chuẩn hóa theo 4 nhóm biển QCVN 41:2019 (tập Test)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _extract_top_confused_pairs(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes_map: dict[int, dict[str, Any]],
    top_n: int = 15,
) -> pd.DataFrame:
    """Liệt kê top các cặp lớp hay bị nhầm lẫn nhất (true != pred)."""
    pair_counts: Counter[tuple[int, int]] = Counter()
    for t, p in zip(y_true, y_pred):
        if int(t) != int(p):
            pair_counts[(int(t), int(p))] += 1

    rows = []
    for (t, p), cnt in pair_counts.most_common(top_n):
        rows.append(
            {
                "true_id": t,
                "true_name": classes_map[t]["name"],
                "true_group": classes_map[t]["group"],
                "pred_id": p,
                "pred_name": classes_map[p]["name"],
                "pred_group": classes_map[p]["group"],
                "error_count": cnt,
            }
        )
    return pd.DataFrame(rows)


def _plot_correct_and_wrong_grid(
    df_test: pd.DataFrame,
    images_bgr: list[np.ndarray],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_conf: np.ndarray,
    classes_map: dict[int, dict[str, Any]],
    model_title: str,
    save_path: Path,
    num_each: int = 8,
) -> None:
    """Hình 5.5: Lưới ảnh dự đoán ĐÚNG (hàng trên) và SAI (hàng dưới) kèm thông số hỗ trợ phân tích lỗi."""
    correct_idx = [i for i in range(len(y_true)) if y_true[i] == y_pred[i]]
    wrong_idx = [i for i in range(len(y_true)) if y_true[i] != y_pred[i]]

    # Chọn ảnh đúng đa dạng lớp (ưu tiên tin cậy cao)
    seen_cls: set[int] = set()
    chosen_correct: list[int] = []
    for i in sorted(correct_idx, key=lambda idx: float(y_conf[idx]), reverse=True):
        c = int(y_true[i])
        if c not in seen_cls:
            chosen_correct.append(i)
            seen_cls.add(c)
        if len(chosen_correct) >= num_each:
            break

    # Chọn ảnh sai (ưu tiên những trường hợp sai với độ tin cậy cao nhất để phân tích sâu)
    chosen_wrong = sorted(wrong_idx, key=lambda idx: float(y_conf[idx]), reverse=True)[:num_each]

    cols = 4
    rows = 4  # 2 hàng đúng + 2 hàng sai
    fig, axes = plt.subplots(rows, cols, figsize=(15, 13.5))

    for ax in axes.ravel():
        ax.axis("off")

    for k, idx in enumerate(chosen_correct[:8]):
        r, c = divmod(k, cols)
        im_rgb = cv2.cvtColor(images_bgr[idx], cv2.COLOR_BGR2RGB)
        axes[r, c].imshow(im_rgb)
        cname = classes_map[int(y_true[idx])]["name"]
        short_c = cname if len(cname) <= 24 else cname[:22] + "…"
        cw, ch = int(df_test.iloc[idx]["crop_w"]), int(df_test.iloc[idx]["crop_h"])
        axes[r, c].set_title(
            f"[ĐÚNG] ID:{y_true[idx]} {short_c}\nConf={y_conf[idx]*100:.1f}% | Crop={cw}×{ch}",
            fontsize=8.2,
            color="#1b5e20",
        )

    for k, idx in enumerate(chosen_wrong[:8]):
        r, c = divmod(k, cols)
        r += 2
        im_rgb = cv2.cvtColor(images_bgr[idx], cv2.COLOR_BGR2RGB)
        axes[r, c].imshow(im_rgb)
        t_name = classes_map[int(y_true[idx])]["name"]
        p_name = classes_map[int(y_pred[idx])]["name"]
        t_short = t_name if len(t_name) <= 20 else t_name[:18] + "…"
        p_short = p_name if len(p_name) <= 20 else p_name[:18] + "…"
        cw, ch = int(df_test.iloc[idx]["crop_w"]), int(df_test.iloc[idx]["crop_h"])
        axes[r, c].set_title(
            f"[SAI] Thật [{y_true[idx]}]: {t_short}\nĐoán [{y_pred[idx]}]: {p_short}\nConf={y_conf[idx]*100:.1f}% | Crop={cw}×{ch}",
            fontsize=7.8,
            color="#b71c1c",
        )

    fig.suptitle(
        f"Lưới ảnh dự đoán ĐÚNG (2 hàng trên) và SAI (2 hàng dưới) — {model_title}",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def _plot_accuracy_fps_tradeoff(df_comp: pd.DataFrame, save_path: Path) -> None:
    """Hình 5.6: Biểu đồ so sánh đánh đổi Accuracy vs Tốc độ (FPS) và Dung lượng (MB)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Subplot 1: Accuracy & F1-macro & F1-weighted
    x = np.arange(len(df_comp))
    w = 0.25
    axes[0].bar(x - w, df_comp["accuracy_pct"], w, label="Accuracy (%)", color="#1f77b4")
    axes[0].bar(x, df_comp["f1_weighted_pct"], w, label="F1-Weighted (%)", color="#2ca02c")
    axes[0].bar(x + w, df_comp["f1_macro_pct"], w, label="F1-Macro (%)", color="#ff7f0e")
    for idx, row in df_comp.iterrows():
        axes[0].text(idx - w, row["accuracy_pct"] + 0.8, f"{row['accuracy_pct']:.1f}", ha="center", fontsize=8)
        axes[0].text(idx, row["f1_weighted_pct"] + 0.8, f"{row['f1_weighted_pct']:.1f}", ha="center", fontsize=8)
        axes[0].text(idx + w, row["f1_macro_pct"] + 0.8, f"{row['f1_macro_pct']:.1f}", ha="center", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df_comp["display_name"], fontsize=9.5)
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Phần trăm (%)")
    axes[0].set_title("So sánh chất lượng phân loại trên tập Test")
    axes[0].legend(loc="lower right")
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    # Subplot 2: Bubble plot Accuracy vs FPS (kích thước bong bóng = dung lượng MB)
    sizes = np.maximum(df_comp["weights_size_mb"].to_numpy() * 10.0, 140.0)
    colors = ["#7f7f7f", "#d62728", "#2ca02c"][: len(df_comp)]
    axes[1].scatter(df_comp["fps"], df_comp["accuracy_pct"], s=sizes, c=colors, alpha=0.75, edgecolors="black")
    max_fps = float(df_comp["fps"].max())
    axes[1].set_xlim(-max_fps * 0.08, max_fps * 1.22)
    axes[1].set_ylim(max(85.0, float(df_comp["accuracy_pct"].min()) - 4.0), 102.0)

    for _, row in df_comp.iterrows():
        fps_v = float(row["fps"])
        acc_v = float(row["accuracy_pct"])
        if str(row["model_key"]) == "resnet50":
            offset, ha = (12, -38), "left"
        elif fps_v > max_fps * 0.75:
            offset, ha = (-10, 18), "right"
        else:
            offset, ha = (0, 16), "center"
        axes[1].annotate(
            f"{row['display_name']}\n({row['weights_size_mb']} MB, {row['total_ms']} ms)",
            (fps_v, acc_v),
            textcoords="offset points",
            xytext=offset,
            ha=ha,
            fontsize=8.5,
            fontweight="bold",
        )
    axes[1].set_xlabel("Tốc độ xử lý (FPS — cao hơn là nhanh hơn)")
    axes[1].set_ylabel("Test Accuracy (%)")
    axes[1].set_title("Đánh đổi Accuracy vs FPS & Dung lượng (kích thước bong bóng = MB)")
    axes[1].grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def evaluate_all_models(
    config_path: str | Path = "configs/config.yaml",
    processed_dir: str | Path | None = None,
    weights_override: dict[str, str | Path] | None = None,
    model_names: list[str] | None = None,
    device_label: str = "CPU/GPU",
) -> dict[str, Any]:
    """
    Chạy đánh giá đầy đủ trên tập TEST cho các mô hình đã có trọng số (`hog_svm`, `resnet50`, `mobilenetv2`).
    """
    cfg = load_config(config_path)
    classes_map = load_classes(cfg["paths"]["classes_file"])
    num_classes = len(classes_map)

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

    display_map = {
        "hog_svm": "M1: HOG + SVM",
        "resnet50": "M2: ResNet50",
        "mobilenetv2": "M3: MobileNetV2",
    }
    target_models = model_names if model_names is not None else ["hog_svm", "resnet50", "mobilenetv2"]
    weights_override = weights_override or {}

    eval_cfg = cfg.get("evaluation", {})
    warmup = int(eval_cfg.get("cpu_benchmark_warmup", 5))
    runs = int(eval_cfg.get("cpu_benchmark_runs", 50))

    comparison_rows: list[dict[str, Any]] = []
    results_by_model: dict[str, dict[str, Any]] = {}
    loaded_classifiers: dict[str, BaseClassifier] = {}

    for m_name in target_models:
        w_path = (
            Path(weights_override[m_name])
            if m_name in weights_override
            else resolve_path(cfg["models"][m_name]["weights_path"])
        )
        if not w_path.exists():
            print(f"[Bỏ qua] Không tìm thấy trọng số cho {m_name} tại: {w_path}")
            continue

        print(f"\nĐang đánh giá {display_map.get(m_name, m_name)} trên {len(test_images)} ảnh TEST...")
        cfg_local = json.loads(json.dumps(cfg))
        cfg_local["models"][m_name]["weights_path"] = str(w_path)
        clf = create_classifier(cfg_local, classes_map, classifier_name=m_name)
        loaded_classifiers[m_name] = clf

        y_pred, y_conf = predict_dataset_batch(m_name, clf, test_images, cfg_local)
        speed = benchmark_single_image_speed(
            m_name, clf, test_images[: min(20, len(test_images))], cfg_local, warmup=warmup, runs=runs
        )
        n_params, size_mb = _get_model_size_and_params(m_name, clf, cfg_local, weights_path=w_path)

        acc = accuracy_score(y_true, y_pred) * 100.0
        p_mac = precision_score(y_true, y_pred, average="macro", zero_division=0) * 100.0
        r_mac = recall_score(y_true, y_pred, average="macro", zero_division=0) * 100.0
        f1_mac = f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0
        p_w = precision_score(y_true, y_pred, average="weighted", zero_division=0) * 100.0
        r_w = recall_score(y_true, y_pred, average="weighted", zero_division=0) * 100.0
        f1_w = f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100.0

        # Độ chính xác ở mức 4 nhóm biển QCVN 41
        y_true_g = [classes_map[int(c)]["group"] for c in y_true]
        y_pred_g = [classes_map[int(c)]["group"] for c in y_pred]
        group_acc = accuracy_score(y_true_g, y_pred_g) * 100.0

        metrics = {
            "model_key": m_name,
            "display_name": display_map.get(m_name, m_name),
            "accuracy_pct": round(acc, 2),
            "group_accuracy_pct": round(group_acc, 2),
            "precision_macro_pct": round(p_mac, 2),
            "recall_macro_pct": round(r_mac, 2),
            "f1_macro_pct": round(f1_mac, 2),
            "precision_weighted_pct": round(p_w, 2),
            "recall_weighted_pct": round(r_w, 2),
            "f1_weighted_pct": round(f1_w, 2),
            "num_params": n_params,
            "weights_size_mb": size_mb,
            "preprocess_ms": speed["preprocess_ms"],
            "infer_ms": speed["infer_ms"],
            "total_ms": speed["total_ms"],
            "fps": speed["fps"],
            "device": device_label,
        }
        comparison_rows.append(metrics)
        results_by_model[m_name] = {
            "display_name": display_map.get(m_name, m_name),
            "metrics": metrics,
            "y_true": y_true,
            "y_pred": y_pred,
            "y_conf": y_conf,
        }

        # Lưu classification report từng lớp ra CSV
        rep_dict = classification_report(
            y_true,
            y_pred,
            labels=list(range(num_classes)),
            target_names=[f"[{i:02d}] {classes_map[i]['name']}" for i in range(num_classes)],
            output_dict=True,
            zero_division=0,
        )
        pd.DataFrame(rep_dict).T.to_csv(
            tables_dir / f"classification_report_{m_name}.csv",
            encoding="utf-8-sig",
        )

        # Lưu top cặp nhầm lẫn cho từng mô hình
        df_pairs = _extract_top_confused_pairs(y_true, y_pred, classes_map, top_n=15)
        df_pairs.to_csv(
            tables_dir / f"top_confused_pairs_{m_name}.csv",
            index=False,
            encoding="utf-8-sig",
        )

        print(
            f"  => Test Acc={acc:.2f}% | Group Acc={group_acc:.2f}% | "
            f"F1-macro={f1_mac:.2f}% | F1-weighted={f1_w:.2f}% | "
            f"{speed['total_ms']} ms/ảnh ({speed['fps']} FPS)"
        )

    if not comparison_rows:
        raise RuntimeError("Không có mô hình nào có trọng số để đánh giá!")

    df_comp = pd.DataFrame(comparison_rows)
    df_comp.to_csv(tables_dir / "table_5_2_model_comparison.csv", index=False, encoding="utf-8-sig")

    # Chọn mô hình có Test Accuracy cao nhất để vẽ CM 52 lớp, lưới ảnh Đúng/Sai và Top cặp nhầm chính
    best_row = df_comp.sort_values("accuracy_pct", ascending=False).iloc[0]
    best_key = str(best_row["model_key"])
    best_res = results_by_model[best_key]

    _plot_confusion_matrix_52(
        y_true=best_res["y_true"],
        y_pred=best_res["y_pred"],
        num_classes=num_classes,
        model_title=best_res["display_name"],
        save_path=figures_dir / "fig_5_3_confusion_matrix_52_classes.png",
    )
    _plot_group_confusion_matrices(
        results_by_model=results_by_model,
        classes_map=classes_map,
        save_path=figures_dir / "fig_5_4_confusion_matrix_4_groups.png",
    )
    _plot_correct_and_wrong_grid(
        df_test=df_test,
        images_bgr=test_images,
        y_true=best_res["y_true"],
        y_pred=best_res["y_pred"],
        y_conf=best_res["y_conf"],
        classes_map=classes_map,
        model_title=best_res["display_name"],
        save_path=figures_dir / "fig_5_5_correct_wrong_predictions.png",
    )
    _plot_accuracy_fps_tradeoff(
        df_comp=df_comp,
        save_path=figures_dir / "fig_5_6_accuracy_fps_tradeoff.png",
    )

    # Lưu top cặp nhầm của mô hình tốt nhất vào bảng chính table_5_3
    df_pairs_best = _extract_top_confused_pairs(
        best_res["y_true"], best_res["y_pred"], classes_map, top_n=15
    )
    df_pairs_best.to_csv(
        tables_dir / "table_5_3_top_confused_pairs.csv", index=False, encoding="utf-8-sig"
    )

    # Xuất Grad-CAM nếu có M2 hoặc M3
    if "resnet50" in loaded_classifiers or "mobilenetv2" in loaded_classifiers:
        from src.evaluation.gradcam import export_gradcam_report_grid

        # Chọn 6 biển báo rõ nét đa dạng 4 nhóm từ tập Test
        df_test["min_side"] = df_test[["crop_w", "crop_h"]].min(axis=1)
        target_cids = [2, 10, 38, 0, 3, 8]
        gc_imgs, gc_names = [], []
        for cid in target_cids:
            sub = df_test[df_test["class_id"] == cid].sort_values("min_side", ascending=False)
            if not sub.empty:
                idx = int(sub.index[0])
                gc_imgs.append(test_images[idx])
                gc_names.append(classes_map[cid]["name"])
        if gc_imgs:
            export_gradcam_report_grid(
                sample_images_bgr=gc_imgs,
                sample_true_names=gc_names,
                config=cfg,
                resnet_clf=loaded_classifiers.get("resnet50"),
                mobilenet_clf=loaded_classifiers.get("mobilenetv2"),
                save_path=figures_dir / "fig_5_8_gradcam_comparison.png",
            )

    summary = {
        "best_model": best_key,
        "best_test_accuracy_pct": float(best_row["accuracy_pct"]),
        "comparison": comparison_rows,
    }
    (tables_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
