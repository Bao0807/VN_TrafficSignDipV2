"""
Kịch bản huấn luyện Mô hình M1 (Baseline truyền thống): HOG + SVM.

Chức năng chính:
1. Nạp dữ liệu đã crop theo ảnh gốc (`data/processed/train`, `val`, `test`) qua `metadata.csv`.
2. Áp dụng oversampling + augmentation an toàn (KHÔNG lật ngang) cho các lớp thiểu số trên tập Train
   kết hợp `class_weight="balanced"` trong `SVC`.
3. Chạy thực nghiệm so sánh 4 cấu hình tiền xử lý trên tập Validation:
     - Không tiền xử lý (chỉ resize 64×64)
     - Chỉ khử nhiễu (Bilateral)
     - Chỉ tăng tương phản (CLAHE trên LAB-L)
     - Đầy đủ (Bilateral + CLAHE)
   Lưu bảng kết quả `reports/tables/table_5_1_preprocessing_comparison_m1.csv`.
4. Huấn luyện mô hình M1 chính thức, lưu trọng số `weights/hog_svm.joblib` và
   lưu thống kê quá trình huấn luyện `weights/hog_svm_summary.json`.
"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.classifiers.hog_svm import extract_hog_features
from src.data.augment import TrafficSignAugmenter, build_oversampled_train_indices
from src.preprocessing import Preprocessor
from src.utils import load_config, read_image_bgr, resolve_path, set_global_seed


def _extract_split_features(
    df_split: pd.DataFrame,
    processed_dir: Path,
    preprocessor: Preprocessor,
    hog_cfg: dict[str, Any],
    augmenter: TrafficSignAugmenter | None = None,
    min_per_class: int = 0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Đọc ảnh của một tập (train/val/test), tiền xử lý (và augment nếu là train) rồi trích HOG."""
    paths = [processed_dir / str(rel) for rel in df_split["crop_relpath"].tolist()]
    labels = df_split["class_id"].astype(int).tolist()

    if augmenter is not None and min_per_class > 0:
        indices, is_extra_flags = build_oversampled_train_indices(
            labels=labels,
            min_per_class=min_per_class,
            seed=seed,
        )
    else:
        indices = list(range(len(paths)))
        is_extra_flags = [False] * len(paths)

    rng = np.random.default_rng(seed)
    feats: list[np.ndarray] = []
    ys: list[int] = []

    # Cache nhẹ ảnh gốc theo đường dẫn để tránh đọc đĩa lặp lại khi oversampling lớp hiếm
    img_cache: dict[int, np.ndarray] = {}
    for idx, is_extra in zip(indices, is_extra_flags):
        if idx not in img_cache:
            img_cache[idx] = read_image_bgr(paths[idx])
        img_bgr = img_cache[idx]

        if is_extra and augmenter is not None:
            img_bgr = augmenter(img_bgr, rng=rng)

        proc_img, _ = preprocessor.process(img_bgr, return_steps=False)
        feat = extract_hog_features(proc_img, hog_cfg)
        feats.append(feat)
        ys.append(labels[idx])

    return np.asarray(feats, dtype=np.float32), np.asarray(ys, dtype=np.int64)


def _build_svm_pipeline(hog_cfg: dict[str, Any], seed: int = 42) -> Pipeline:
    """Tạo Pipeline chuẩn scikit-learn: StandardScaler + SVC(RBF, class_weight='balanced')."""
    svm = SVC(
        C=float(hog_cfg.get("svm_C", 10.0)),
        kernel=str(hog_cfg.get("svm_kernel", "rbf")),
        gamma=hog_cfg.get("svm_gamma", "scale"),
        class_weight=hog_cfg.get("class_weight", "balanced"),
        probability=True,
        random_state=seed,
    )
    return Pipeline([("scaler", StandardScaler()), ("svm", svm)])


def train_hog_svm(
    config_path: str | Path = "configs/config.yaml",
    processed_dir: str | Path | None = None,
    run_preprocessing_comparison: bool = True,
) -> dict[str, Any]:
    """
    Huấn luyện mô hình M1 (HOG + SVM) và chạy so sánh các kỹ thuật tiền xử lý trên tập Val.
    Tuyệt đối KHÔNG dùng tập Test để chọn siêu tham số hay kỹ thuật tiền xử lý.
    """
    cfg = load_config(config_path)
    seed = int(cfg["project"].get("seed", 42))
    set_global_seed(seed)

    proc_dir = resolve_path(
        processed_dir if processed_dir is not None else cfg["paths"]["processed_dir"]
    )
    tables_dir = resolve_path(cfg["paths"]["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)

    hog_cfg = cfg["models"]["hog_svm"]
    weights_path = resolve_path(hog_cfg["weights_path"])
    weights_path.parent.mkdir(parents=True, exist_ok=True)

    df_meta = pd.read_csv(proc_dir / "metadata.csv")
    df_train = df_meta[df_meta["split"] == "train"].reset_index(drop=True)
    df_val = df_meta[df_meta["split"] == "val"].reset_index(drop=True)

    min_per_class = int(cfg["dataset"].get("train_oversample_min_per_class", 30))
    augmenter = TrafficSignAugmenter(cfg["augmentation"], seed=seed)

    # -------------------------------------------------------------------------
    # 1. So sánh định lượng 4 kỹ thuật tiền xử lý trên tập Validation
    # -------------------------------------------------------------------------
    preproc_rows: list[dict[str, Any]] = []
    if run_preprocessing_comparison:
        variants = [
            ("Không tiền xử lý (chỉ Resize 64×64)", False, "none", False, "none"),
            ("Khử nhiễu Gaussian (3×3)", True, "gaussian", False, "none"),
            ("Khử nhiễu Bilateral (d=5)", True, "bilateral", False, "none"),
            ("Tăng tương phản CLAHE (LAB-L)", False, "none", True, "clahe"),
            ("Đầy đủ: Bilateral + CLAHE [Đề xuất]", True, "bilateral", True, "clahe"),
        ]
        print("Đang so sánh 5 cấu hình tiền xử lý với HOG+SVM trên tập Validation...")
        for label, d_en, d_meth, c_en, c_meth in variants:
            cfg_v = deepcopy(cfg)
            cfg_v["preprocessing"]["denoise"]["enabled"] = d_en
            cfg_v["preprocessing"]["denoise"]["method"] = d_meth
            cfg_v["preprocessing"]["contrast"]["enabled"] = c_en
            cfg_v["preprocessing"]["contrast"]["method"] = c_meth

            t0 = time.perf_counter()
            pre_v = Preprocessor(cfg_v, model_type="hog_svm")
            X_tr, y_tr = _extract_split_features(
                df_train, proc_dir, pre_v, hog_cfg, augmenter=augmenter, min_per_class=min_per_class, seed=seed
            )
            X_va, y_va = _extract_split_features(
                df_val, proc_dir, pre_v, hog_cfg, augmenter=None, min_per_class=0, seed=seed
            )
            # Dùng SVC probability=False khi so sánh nhanh (nhanh hơn 5× mà kết quả phân loại giống hệt!)
            fast_svm = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "svm",
                        SVC(
                            C=float(hog_cfg.get("svm_C", 10.0)),
                            kernel=str(hog_cfg.get("svm_kernel", "rbf")),
                            gamma=hog_cfg.get("svm_gamma", "scale"),
                            class_weight=hog_cfg.get("class_weight", "balanced"),
                            probability=False,
                            random_state=seed,
                        ),
                    ),
                ]
            )
            fast_svm.fit(X_tr, y_tr)
            y_pred_va = fast_svm.predict(X_va)
            elapsed = time.perf_counter() - t0

            row = {
                "variant": label,
                "denoise": d_meth if d_en else "none",
                "contrast": c_meth if c_en else "none",
                "val_accuracy": round(float(accuracy_score(y_va, y_pred_va)) * 100.0, 2),
                "val_f1_macro": round(float(f1_score(y_va, y_pred_va, average="macro", zero_division=0)) * 100.0, 2),
                "val_f1_weighted": round(float(f1_score(y_va, y_pred_va, average="weighted", zero_division=0)) * 100.0, 2),
                "fit_time_sec": round(elapsed, 2),
            }
            preproc_rows.append(row)
            print(
                f"  - {label:40s} | Val Acc={row['val_accuracy']:6.2f}% | "
                f"F1-macro={row['val_f1_macro']:6.2f}% | F1-weighted={row['val_f1_weighted']:6.2f}% ({row['fit_time_sec']}s)"
            )

        pd.DataFrame(preproc_rows).to_csv(
            tables_dir / "table_5_1_preprocessing_comparison_m1.csv",
            index=False,
            encoding="utf-8-sig",
        )

    # -------------------------------------------------------------------------
    # 2. Huấn luyện mô hình M1 chính thức (probability=True để tính confidence & top-3)
    # -------------------------------------------------------------------------
    print("\nĐang huấn luyện mô hình M1 chính thức (HOG + SVM, probability=True)...")
    t_start = time.perf_counter()
    pre_main = Preprocessor(cfg, model_type="hog_svm")

    X_train, y_train = _extract_split_features(
        df_train,
        proc_dir,
        pre_main,
        hog_cfg,
        augmenter=augmenter,
        min_per_class=min_per_class,
        seed=seed,
    )
    X_val, y_val = _extract_split_features(
        df_val,
        proc_dir,
        pre_main,
        hog_cfg,
        augmenter=None,
        min_per_class=0,
        seed=seed,
    )
    t_feat = time.perf_counter() - t_start
    print(f"  - Trích xuất HOG xong trong {t_feat:.1f}s | X_train={X_train.shape}, X_val={X_val.shape}")

    model = _build_svm_pipeline(hog_cfg, seed=seed)
    t_fit0 = time.perf_counter()
    model.fit(X_train, y_train)
    t_fit = time.perf_counter() - t_fit0

    y_pred_train = model.predict(X_train)
    y_pred_val = model.predict(X_val)

    train_acc = float(accuracy_score(y_train, y_pred_train)) * 100.0
    val_acc = float(accuracy_score(y_val, y_pred_val)) * 100.0
    val_f1_macro = float(f1_score(y_val, y_pred_val, average="macro", zero_division=0)) * 100.0
    val_f1_weighted = float(f1_score(y_val, y_pred_val, average="weighted", zero_division=0)) * 100.0

    # Lưu trọng số dạng joblib kèm cấu hình HOG để đảm bảo suy luận khớp 100%
    bundle = {
        "model": model,
        "hog_cfg": deepcopy(hog_cfg),
        "feature_dim": int(X_train.shape[1]),
        "num_classes": int(len(model.classes_)),
    }
    joblib.dump(bundle, weights_path, compress=3)
    size_mb = weights_path.stat().st_size / (1024 * 1024)

    summary: dict[str, Any] = {
        "model_name": "M1_HOG_SVM",
        "seed": seed,
        "feature_dim": int(X_train.shape[1]),
        "num_train_samples_raw": int(len(df_train)),
        "num_train_samples_after_oversample": int(len(X_train)),
        "num_val_samples": int(len(X_val)),
        "num_classes": int(len(model.classes_)),
        "num_support_vectors": int(model.named_steps["svm"].support_vectors_.shape[0]),
        "feature_extract_sec": round(t_feat, 2),
        "svm_fit_sec": round(t_fit, 2),
        "weights_path": str(weights_path),
        "weights_size_mb": round(size_mb, 2),
        "train_accuracy_pct": round(train_acc, 2),
        "val_accuracy_pct": round(val_acc, 2),
        "val_f1_macro_pct": round(val_f1_macro, 2),
        "val_f1_weighted_pct": round(val_f1_weighted, 2),
        "preprocessing_comparison": preproc_rows,
    }

    summary_path = weights_path.parent / "hog_svm_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 70)
    print("HOÀN TẤT HUẤN LUYỆN M1 (HOG + SVM)")
    print("=" * 70)
    print(f"  - Số chiều đặc trưng HOG : {summary['feature_dim']}")
    print(f"  - Số Support Vectors     : {summary['num_support_vectors']}")
    print(f"  - Train Accuracy         : {summary['train_accuracy_pct']:.2f}%")
    print(f"  - Val Accuracy           : {summary['val_accuracy_pct']:.2f}%")
    print(f"  - Val F1 (macro/weighted): {summary['val_f1_macro_pct']:.2f}% / {summary['val_f1_weighted_pct']:.2f}%")
    print(f"  - Thời gian fit SVM      : {summary['svm_fit_sec']}s")
    print(f"  - Trọng số đã lưu        : {weights_path} ({summary['weights_size_mb']} MB)")
    print("=" * 70)
    return summary


if __name__ == "__main__":
    train_hog_svm()
