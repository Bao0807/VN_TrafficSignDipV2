"""
Hoàn thiện Giai đoạn 6 tại máy Windows (CPU):
1. Đánh giá bổ sung M1 (`HOG + SVM`) trên đúng tập TEST (1.258 ảnh) và 5 phép kiểm thử
   độ bền vững (Robustness), sau đó gộp sạch cùng kết quả M2 (`ResNet50`) và M3 (`MobileNetV2`)
   đã chạy trên Colab GPU.
2. Đo tốc độ suy luận thực tế trên **CPU laptop Windows** (ms/ảnh và FPS) cho cả 3 mô hình M1, M2, M3.
3. Xuất lại bản hoàn chỉnh đủ 3 mô hình cho:
   - `reports/tables/table_5_2_model_comparison.csv`
   - `reports/tables/table_5_4_robustness.csv`
   - `reports/tables/classification_report_hog_svm.csv` & `top_confused_pairs_hog_svm.csv`
   - `reports/figures/fig_5_4_confusion_matrix_4_groups.png` (M1 vs M2 vs M3)
   - `reports/figures/fig_5_6_accuracy_fps_tradeoff.png` (với FPS CPU Windows thật!)
   - `reports/figures/fig_5_7_robustness_curves.png` (đủ 3 đường M1, M2, M3!)
"""

from __future__ import annotations

import json
import os
import platform
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import pandas as pd
import tensorflow as tf

tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(1)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

from src.evaluation.evaluate import (
    _extract_top_confused_pairs,
    _get_model_size_and_params,
    _plot_accuracy_fps_tradeoff,
    _plot_group_confusion_matrices,
    benchmark_single_image_speed,
    predict_dataset_batch,
)
from src.evaluation.robustness import (
    _plot_robustness_curves,
    apply_brightness,
    apply_downscale,
    apply_gaussian_blur,
    apply_gaussian_noise,
    apply_rotation,
)
from src.pipeline import create_classifier
from src.utils import load_classes, load_config, read_image_bgr, resolve_path


def finalize_all_three_models_local(config_path: str | Path = "configs/config.yaml") -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    cfg = load_config(config_path)
    classes_map = load_classes(cfg["paths"]["classes_file"])
    num_classes = len(classes_map)
    seed = int(cfg["project"].get("seed", 42))

    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    tables_dir = resolve_path(cfg["paths"]["tables_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])

    df_meta = pd.read_csv(proc_dir / "metadata.csv")
    df_test = df_meta[df_meta["split"] == "test"].reset_index(drop=True)
    test_images = [read_image_bgr(proc_dir / str(rel)) for rel in df_test["crop_relpath"].tolist()]
    y_true = df_test["class_id"].astype(int).to_numpy()
    y_true_g = [classes_map[int(c)]["group"] for c in y_true]

    cpu_label = f"Windows CPU ({(platform.processor() or 'x86_64')[:30]})"
    print(f"Thiết bị đo tốc độ: {cpu_label}")

    # 1. Nạp đủ 3 mô hình M1, M2, M3
    clf_m1 = create_classifier(cfg, classes_map, "hog_svm")
    clf_m2 = create_classifier(cfg, classes_map, "resnet50")
    clf_m3 = create_classifier(cfg, classes_map, "mobilenetv2")

    # 2. Đo tốc độ CPU Windows thực tế cho cả 3 mô hình (warmup=5, runs=30)
    print("\n--- ĐO TỐC ĐỘ THỰC TẾ TRÊN CPU LAPTOP WINDOWS ---")
    sample_bench = test_images[:20]
    cpu_speeds: dict[str, dict[str, Any]] = {}
    for m_key, clf, disp in [
        ("hog_svm", clf_m1, "M1: HOG + SVM"),
        ("resnet50", clf_m2, "M2: ResNet50"),
        ("mobilenetv2", clf_m3, "M3: MobileNetV2"),
    ]:
        sp = benchmark_single_image_speed(m_key, clf, sample_bench, cfg, warmup=5, runs=30)
        n_params, size_mb = _get_model_size_and_params(m_key, clf, cfg)
        cpu_speeds[m_key] = {**sp, "num_params": n_params, "weights_size_mb": size_mb}
        print(
            f"  {disp:18s}: pre={sp['preprocess_ms']:5.1f} ms | infer={sp['infer_ms']:6.1f} ms | "
            f"total={sp['total_ms']:6.1f} ms | FPS={sp['fps']:6.2f} | size={size_mb:.2f} MB"
        )

    # 3. Đánh giá tập TEST cho M1 (HOG + SVM) và lấy lại dự đoán của M2, M3 cho CM 4 nhóm
    print("\n--- ĐÁNH GIÁ TẬP TEST CHO M1 (HOG + SVM) & TỔNG HỢP 3 MÔ HÌNH ---")
    y_pred_m1, _ = predict_dataset_batch("hog_svm", clf_m1, test_images, cfg)
    y_pred_m1_g = [classes_map[int(c)]["group"] for c in y_pred_m1]

    m1_row = {
        "model_key": "hog_svm",
        "display_name": "M1: HOG + SVM",
        "accuracy_pct": round(accuracy_score(y_true, y_pred_m1) * 100.0, 2),
        "group_accuracy_pct": round(accuracy_score(y_true_g, y_pred_m1_g) * 100.0, 2),
        "precision_macro_pct": round(precision_score(y_true, y_pred_m1, average="macro", zero_division=0) * 100.0, 2),
        "recall_macro_pct": round(recall_score(y_true, y_pred_m1, average="macro", zero_division=0) * 100.0, 2),
        "f1_macro_pct": round(f1_score(y_true, y_pred_m1, average="macro", zero_division=0) * 100.0, 2),
        "precision_weighted_pct": round(precision_score(y_true, y_pred_m1, average="weighted", zero_division=0) * 100.0, 2),
        "recall_weighted_pct": round(recall_score(y_true, y_pred_m1, average="weighted", zero_division=0) * 100.0, 2),
        "f1_weighted_pct": round(f1_score(y_true, y_pred_m1, average="weighted", zero_division=0) * 100.0, 2),
        "num_params": cpu_speeds["hog_svm"]["num_params"],
        "weights_size_mb": cpu_speeds["hog_svm"]["weights_size_mb"],
        "preprocess_ms": cpu_speeds["hog_svm"]["preprocess_ms"],
        "infer_ms": cpu_speeds["hog_svm"]["infer_ms"],
        "total_ms": cpu_speeds["hog_svm"]["total_ms"],
        "fps": cpu_speeds["hog_svm"]["fps"],
        "device": cpu_label,
    }
    print(
        f"  M1: HOG + SVM     => Test Acc={m1_row['accuracy_pct']:.2f}% | "
        f"Group Acc={m1_row['group_accuracy_pct']:.2f}% | "
        f"F1-macro={m1_row['f1_macro_pct']:.2f}% | F1-weighted={m1_row['f1_weighted_pct']:.2f}%"
    )

    # Lưu classification report & top cặp nhầm của M1
    rep_m1 = classification_report(
        y_true,
        y_pred_m1,
        labels=list(range(num_classes)),
        target_names=[f"[{i:02d}] {classes_map[i]['name']}" for i in range(num_classes)],
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(rep_m1).T.to_csv(
        tables_dir / "classification_report_hog_svm.csv", encoding="utf-8-sig"
    )
    _extract_top_confused_pairs(y_true, y_pred_m1, classes_map, top_n=15).to_csv(
        tables_dir / "top_confused_pairs_hog_svm.csv", index=False, encoding="utf-8-sig"
    )

    # Gộp M1 + M2 + M3 vào table_5_2_model_comparison.csv với tốc độ CPU Windows thật
    df_existing = pd.read_csv(tables_dir / "table_5_2_model_comparison.csv")
    df_existing = df_existing[df_existing["model_key"] != "hog_svm"].copy()
    for idx, row in df_existing.iterrows():
        mk = str(row["model_key"])
        if mk in cpu_speeds:
            for c in ("preprocess_ms", "infer_ms", "total_ms", "fps", "weights_size_mb", "num_params"):
                df_existing.at[idx, c] = cpu_speeds[mk][c]
            df_existing.at[idx, "device"] = cpu_label

    df_comp = pd.concat([pd.DataFrame([m1_row]), df_existing], ignore_index=True)
    df_comp.to_csv(tables_dir / "table_5_2_model_comparison.csv", index=False, encoding="utf-8-sig")

    # Cập nhật evaluation_summary.json
    best_r = df_comp.sort_values("accuracy_pct", ascending=False).iloc[0]
    (tables_dir / "evaluation_summary.json").write_text(
        json.dumps(
            {
                "best_model": str(best_r["model_key"]),
                "best_test_accuracy_pct": float(best_r["accuracy_pct"]),
                "comparison": df_comp.to_dict(orient="records"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # Vẽ lại biểu đồ đánh đổi Accuracy vs FPS (đủ 3 mô hình trên CPU Windows thật)
    _plot_accuracy_fps_tradeoff(df_comp, figures_dir / "fig_5_6_accuracy_fps_tradeoff.png")

    # Vẽ lại Confusion Matrix 4 nhóm biển đủ cả 3 mô hình M1, M2, M3
    print("\n--- TÍNH DỰ ĐOÁN M2 & M3 CHO MA TRẬN NHẦM LẪN 4 NHÓM BIỂN (3 MÔ HÌNH) ---")
    y_pred_m2, _ = predict_dataset_batch("resnet50", clf_m2, test_images, cfg, batch_size=32)
    y_pred_m3, _ = predict_dataset_batch("mobilenetv2", clf_m3, test_images, cfg, batch_size=32)

    m2_metrics = df_comp[df_comp["model_key"] == "resnet50"].iloc[0].to_dict()
    m3_metrics = df_comp[df_comp["model_key"] == "mobilenetv2"].iloc[0].to_dict()
    results_3 = {
        "hog_svm": {"display_name": "M1: HOG + SVM", "metrics": m1_row, "y_true": y_true, "y_pred": y_pred_m1},
        "resnet50": {"display_name": "M2: ResNet50", "metrics": m2_metrics, "y_true": y_true, "y_pred": y_pred_m2},
        "mobilenetv2": {"display_name": "M3: MobileNetV2", "metrics": m3_metrics, "y_true": y_true, "y_pred": y_pred_m3},
    }
    _plot_group_confusion_matrices(
        results_by_model=results_3,
        classes_map=classes_map,
        save_path=figures_dir / "fig_5_4_confusion_matrix_4_groups.png",
    )

    # 4. Chạy Robustness cho M1 (HOG + SVM) bằng predict() trực tiếp và gộp vào table_5_4 + fig_5_7
    print("\n--- CHẠY KIỂM THỬ ĐỘ BỀN VỮNG (ROBUSTNESS) CHO M1 (HOG + SVM) ---")
    from src.classifiers.hog_svm import extract_hog_features
    from src.preprocessing import Preprocessor

    pre_m1 = Preprocessor(cfg, "hog_svm")
    rob_cfg = cfg["evaluation"]["robustness"]
    scenarios = [
        ("brightness", rob_cfg["brightness_factors"], lambda im, lv, rng: apply_brightness(im, lv)),
        ("gaussian_noise", rob_cfg["gaussian_noise_sigmas"], lambda im, lv, rng: apply_gaussian_noise(im, lv, rng)),
        ("blur", rob_cfg["blur_kernels"], lambda im, lv, rng: apply_gaussian_blur(im, lv)),
        ("rotation", rob_cfg["rotation_angles"], lambda im, lv, rng: apply_rotation(im, lv)),
        ("downscale", rob_cfg["downscale_factors"], lambda im, lv, rng: apply_downscale(im, lv)),
    ]
    m1_rob_rows: list[dict[str, Any]] = []
    for pkey, levels, fn in scenarios:
        for lv in levels:
            rng = np.random.default_rng(seed)
            feats = np.asarray(
                [
                    extract_hog_features(pre_m1.process(fn(im, lv, rng), return_steps=False)[0], clf_m1.hog_cfg)
                    for im in test_images
                ],
                dtype=np.float32,
            )
            yp = clf_m1.model.predict(feats)
            acc = round(float(accuracy_score(y_true, yp)) * 100.0, 2)
            m1_rob_rows.append(
                {
                    "perturbation": pkey,
                    "level": float(lv),
                    "model_key": "hog_svm",
                    "display_name": "M1: HOG + SVM",
                    "accuracy_pct": acc,
                }
            )
            print(f"  - {pkey}={lv} | M1 HOG+SVM: Acc={acc:.2f}%")

    df_rob_existing = pd.read_csv(tables_dir / "table_5_4_robustness.csv")
    df_rob_existing = df_rob_existing[df_rob_existing["model_key"] != "hog_svm"].copy()
    df_rob_all = pd.concat([pd.DataFrame(m1_rob_rows), df_rob_existing], ignore_index=True)
    df_rob_all.to_csv(tables_dir / "table_5_4_robustness.csv", index=False, encoding="utf-8-sig")
    _plot_robustness_curves(df_rob_all, figures_dir / "fig_5_7_robustness_curves.png")

    # 5. Xuất lại fig_5_8 Grad-CAM dùng pre-softmax logit (tránh bão hòa khi confidence = 100%)
    print("\n--- XUẤT LẠI GRAD-CAM (PRE-SOFTMAX LOGITS) CHO M2 & M3 ---")
    from src.evaluation.gradcam import export_gradcam_report_grid

    df_test["min_side"] = df_test[["crop_w", "crop_h"]].min(axis=1)
    gc_imgs, gc_names = [], []
    for cid in [2, 10, 38, 0, 3, 8]:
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
            resnet_clf=clf_m2,
            mobilenet_clf=clf_m3,
            save_path=figures_dir / "fig_5_8_gradcam_comparison.png",
        )

    print("\n=== HOÀN TẤT GỘP ĐÁNH GIÁ 3 MÔ HÌNH & ĐO FPS CPU WINDOWS! ===")


if __name__ == "__main__":
    finalize_all_three_models_local()
