"""
Đo tốc độ suy luận thực tế trên CPU laptop Windows (ms/ảnh và FPS) cho cả 3 mô hình
M1 (HOG+SVM), M2 (ResNet50), M3 (MobileNetV2), đồng thời cập nhật bảng `table_5_2_model_comparison.csv`
và vẽ lại biểu đồ đánh đổi Accuracy vs FPS & Dung lượng (`fig_5_6_accuracy_fps_tradeoff.png`).
"""

from __future__ import annotations

import json
import os
import platform
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import pandas as pd

from src.evaluation.evaluate import (
    _get_model_size_and_params,
    _plot_accuracy_fps_tradeoff,
    benchmark_single_image_speed,
)
from src.pipeline import create_classifier
from src.utils import load_classes, load_config, read_image_bgr, resolve_path


def run_cpu_benchmark(config_path: str | Path = "configs/config.yaml") -> pd.DataFrame:
    """Chạy đo tốc độ thuần CPU trên máy laptop Windows (ép tắt GPU nếu có)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    cfg = load_config(config_path)
    classes_map = load_classes(cfg["paths"]["classes_file"])
    tables_dir = resolve_path(cfg["paths"]["tables_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    samples_dir = resolve_path(cfg["paths"].get("sample_images_dir", "data/samples"))

    sample_files = sorted(samples_dir.glob("*.png"))
    if not sample_files:
        proc_dir = resolve_path(cfg["paths"]["processed_dir"])
        df_meta = pd.read_csv(proc_dir / "metadata.csv")
        sample_files = [
            proc_dir / str(rel)
            for rel in df_meta[df_meta["split"] == "test"]["crop_relpath"].head(16).tolist()
        ]
    sample_imgs = [read_image_bgr(p) for p in sample_files[:16]]

    eval_cfg = cfg.get("evaluation", {})
    warmup = int(eval_cfg.get("cpu_benchmark_warmup", 5))
    runs = int(eval_cfg.get("cpu_benchmark_runs", 50))
    cpu_name = platform.processor() or "Windows CPU"

    rows: list[dict[str, Any]] = []
    for m_key, display in [
        ("hog_svm", "M1: HOG + SVM"),
        ("resnet50", "M2: ResNet50"),
        ("mobilenetv2", "M3: MobileNetV2"),
    ]:
        w_path = resolve_path(cfg["models"][m_key]["weights_path"])
        if not w_path.exists():
            print(f"[CPU Benchmark - Bỏ qua] Chưa có trọng số: {w_path}")
            continue

        clf = create_classifier(cfg, classes_map, classifier_name=m_key)
        speed = benchmark_single_image_speed(
            m_key, clf, sample_imgs, cfg, warmup=warmup, runs=runs
        )
        n_params, size_mb = _get_model_size_and_params(m_key, clf, cfg, weights_path=w_path)
        row = {
            "model_key": m_key,
            "display_name": display,
            "num_params": n_params,
            "weights_size_mb": size_mb,
            "preprocess_ms": speed["preprocess_ms"],
            "infer_ms": speed["infer_ms"],
            "total_ms": speed["total_ms"],
            "fps": speed["fps"],
            "device": f"Windows CPU ({cpu_name[:35]})",
        }
        rows.append(row)
        print(
            f"  - {display:18s}: pre={speed['preprocess_ms']:5.1f} ms | "
            f"infer={speed['infer_ms']:6.1f} ms | total={speed['total_ms']:6.1f} ms | "
            f"FPS={speed['fps']:6.2f} | size={size_mb:.2f} MB"
        )

    df_cpu = pd.DataFrame(rows)
    tables_dir.mkdir(parents=True, exist_ok=True)
    df_cpu.to_csv(tables_dir / "cpu_benchmark_windows.csv", index=False, encoding="utf-8-sig")

    # Nếu đã có bảng so sánh tổng hợp từ Colab (table_5_2), cập nhật lại cột tốc độ bằng số đo CPU Windows thật!
    comp_path = tables_dir / "table_5_2_model_comparison.csv"
    if comp_path.exists() and not df_cpu.empty:
        df_comp = pd.read_csv(comp_path)
        cpu_map = {r["model_key"]: r for r in rows}
        for idx, r in df_comp.iterrows():
            mk = str(r["model_key"])
            if mk in cpu_map:
                for col in ("preprocess_ms", "infer_ms", "total_ms", "fps", "device", "weights_size_mb", "num_params"):
                    df_comp.at[idx, col] = cpu_map[mk][col]
        df_comp.to_csv(comp_path, index=False, encoding="utf-8-sig")
        _plot_accuracy_fps_tradeoff(df_comp, figures_dir / "fig_5_6_accuracy_fps_tradeoff.png")
        print(f"Đã cập nhật số đo tốc độ CPU Windows thật vào {comp_path} và vẽ lại fig_5_6!")

    return df_cpu


if __name__ == "__main__":
    run_cpu_benchmark()
