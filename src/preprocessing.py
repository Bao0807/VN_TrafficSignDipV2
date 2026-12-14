"""
Bộ tiền xử lý ảnh biển báo giao thông tập trung trong một tệp duy nhất (`src/preprocessing.py`).

Luồng xử lý chuẩn:
    Ảnh crop (BGR)
        -> (1) Khử nhiễu: Gaussian Blur / Median Blur / Bilateral Filter
        -> (2) Tăng tương phản trên kênh độ sáng (L của LAB, Y của YCrCb, V của HSV):
               Histogram Equalization hoặc CLAHE
        -> (3) Thay đổi kích thước chuẩn từng mô hình:
               64×64 cho M1 (HOG+SVM); 224×224 cho M2 (ResNet50) và M3 (MobileNetV2)
        -> (4) Chuẩn hóa giá trị pixel đúng hàm `preprocess_input` tương ứng của thư viện chuẩn

Ngoài ra cung cấp hàm `export_preprocessing_report_figures()` để xuất bộ ảnh minh họa
trước/sau từng kỹ thuật tiền xử lý phục vụ trực tiếp việc phân tích và báo cáo.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


class Preprocessor:
    """Tiền xử lý ảnh biển báo theo cấu hình trong configs/config.yaml."""

    def __init__(self, config: dict[str, Any], model_type: str = "mobilenetv2") -> None:
        self.config = config
        self.model_type = model_type.strip().lower()
        self.pre_cfg = config.get("preprocessing", {})

        sizes_cfg = self.pre_cfg.get("image_sizes", {})
        default_size = [64, 64] if self.model_type == "hog_svm" else [224, 224]
        target = sizes_cfg.get(self.model_type, default_size)
        self.target_size: tuple[int, int] = (int(target[0]), int(target[1]))  # (width, height)

    def apply_denoise(self, img_bgr: np.ndarray) -> np.ndarray:
        """
        Khử nhiễu ảnh đầu vào (Gaussian / Median / Bilateral / none).
        - Gaussian: làm mịn đều, nhanh, nhưng có thể làm mờ nhẹ biên chữ số tốc độ.
        - Median: hiệu quả cao với nhiễu muối tiêu, giữ biên tốt hơn Gaussian.
        - Bilateral (mặc định): làm mịn vùng đồng nhất nhưng BẢO TOÀN cạnh sắc nét
          (viền đỏ/xanh/vàng và ký hiệu trên biển báo).
        """
        denoise_cfg = self.pre_cfg.get("denoise", {})
        if not denoise_cfg.get("enabled", True):
            return img_bgr

        method = str(denoise_cfg.get("method", "none")).strip().lower()
        if method == "none":
            return img_bgr
        if method == "gaussian":
            k = int(denoise_cfg.get("gaussian_ksize", 3))
            k = k if k % 2 == 1 else k + 1
            return cv2.GaussianBlur(img_bgr, (k, k), 0)
        if method == "median":
            k = int(denoise_cfg.get("median_ksize", 3))
            k = k if k % 2 == 1 else k + 1
            return cv2.medianBlur(img_bgr, k)
        if method == "bilateral":
            d = int(denoise_cfg.get("bilateral_d", 5))
            sc = float(denoise_cfg.get("bilateral_sigma_color", 50))
            ss = float(denoise_cfg.get("bilateral_sigma_space", 50))
            return cv2.bilateralFilter(img_bgr, d, sc, ss)
        raise ValueError(f"Phương pháp khử nhiễu không hợp lệ: {method}")

    def apply_contrast(self, img_bgr: np.ndarray) -> np.ndarray:
        """
        Tăng tương phản CHỈ trên kênh độ sáng (L trong LAB, Y trong YCrCb, V trong HSV):
        - Giúp phục hồi chi tiết ở biển báo bị ngược sáng, tối hoặc lóa nắng.
        - KHÔNG cân bằng trực tiếp 3 kênh B-G-R vì sẽ làm biến dạng màu đỏ/xanh/vàng đặc trưng.
        - CLAHE (mặc định) chia ảnh thành lưới ô nhỏ (8×8) và giới hạn ngưỡng cắt (clipLimit=2.0),
          tránh khuếch đại nhiễu nền so với Histogram Equalization toàn cục.
        """
        contrast_cfg = self.pre_cfg.get("contrast", {})
        if not contrast_cfg.get("enabled", True):
            return img_bgr

        method = str(contrast_cfg.get("method", "none")).strip().lower()
        if method == "none":
            return img_bgr

        color_space = str(contrast_cfg.get("color_space", "LAB")).strip().upper()
        if color_space == "LAB":
            converted = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
            lum_idx = 0
            back_code = cv2.COLOR_LAB2BGR
        elif color_space == "YCRCB":
            converted = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
            lum_idx = 0
            back_code = cv2.COLOR_YCrCb2BGR
        elif color_space == "HSV":
            converted = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
            lum_idx = 2
            back_code = cv2.COLOR_HSV2BGR
        else:
            raise ValueError(f"Không gian màu tăng tương phản không hợp lệ: {color_space}")

        channels = list(cv2.split(converted))
        if method == "hist_eq":
            channels[lum_idx] = cv2.equalizeHist(channels[lum_idx])
        elif method == "clahe":
            clip_limit = float(contrast_cfg.get("clahe_clip_limit", 2.0))
            grid = contrast_cfg.get("clahe_tile_grid_size", [8, 8])
            clahe = cv2.createCLAHE(
                clipLimit=clip_limit,
                tileGridSize=(int(grid[0]), int(grid[1])),
            )
            channels[lum_idx] = clahe.apply(channels[lum_idx])
        else:
            raise ValueError(f"Phương pháp tăng tương phản không hợp lệ: {method}")

        merged = cv2.merge(channels)
        return cv2.cvtColor(merged, back_code)

    def apply_resize(self, img_bgr: np.ndarray) -> np.ndarray:
        """
        Thay đổi kích thước ảnh về kích thước chuẩn của mô hình.
        - Thu nhỏ: dùng INTER_AREA tránh răng cưa (aliasing).
        - Phóng to: dùng INTER_CUBIC giữ biên mượt hơn so với INTER_LINEAR.
        """
        w, h = self.target_size
        interp = cv2.INTER_AREA if (img_bgr.shape[1] > w or img_bgr.shape[0] > h) else cv2.INTER_CUBIC
        return cv2.resize(img_bgr, (w, h), interpolation=interp)

    def apply_normalize(self, img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Chuẩn hóa giá trị pixel khớp 100% chuẩn đầu vào từng mô hình:
        - `hog_svm`: RGB float32 trong [0, 1].
        - `resnet50`: dùng `keras.applications.resnet50.preprocess_input` (RGB -> BGR & trừ mean ImageNet).
        - `mobilenetv2`: dùng `keras.applications.mobilenet_v2.preprocess_input` (quy RGB về [-1, 1]).

        Trả về:
            - `model_input`: mảng float32 đưa thẳng vào Classifier.
            - `vis_bgr`: ảnh BGR uint8 [0, 255] để hiển thị minh họa bước chuẩn hóa trên demo.
        """
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        if self.model_type == "hog_svm":
            model_input = img_rgb.astype(np.float32) / 255.0
            vis_bgr = img_bgr.copy()
            return model_input, vis_bgr

        if self.model_type == "resnet50":
            x = img_rgb.astype(np.float32)
            try:
                from tensorflow.keras.applications.resnet50 import preprocess_input

                model_input = preprocess_input(x.copy())
            except ImportError:
                model_input = img_bgr.astype(np.float32)
                model_input[..., 0] -= 103.939
                model_input[..., 1] -= 116.779
                model_input[..., 2] -= 123.68
            vis_bgr = self._to_visual_uint8(model_input, is_rgb=False)
            return model_input, vis_bgr

        if self.model_type == "mobilenetv2":
            x = img_rgb.astype(np.float32)
            try:
                from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

                model_input = preprocess_input(x.copy())
            except ImportError:
                model_input = (x / 127.5) - 1.0
            vis_bgr = self._to_visual_uint8(model_input, is_rgb=True)
            return model_input, vis_bgr

        model_input = img_rgb.astype(np.float32) / 255.0
        return model_input, img_bgr.copy()

    @staticmethod
    def _to_visual_uint8(arr: np.ndarray, is_rgb: bool = True) -> np.ndarray:
        """Quy đổi mảng float chuẩn hóa về ảnh BGR uint8 [0, 255] để trực quan hóa."""
        min_v = float(arr.min())
        max_v = float(arr.max())
        if max_v - min_v < 1e-6:
            scaled = np.zeros_like(arr, dtype=np.uint8)
        else:
            scaled = ((arr - min_v) / (max_v - min_v) * 255.0).clip(0, 255).astype(np.uint8)
        return cv2.cvtColor(scaled, cv2.COLOR_RGB2BGR) if is_rgb else scaled

    def process_to_uint8_bgr(self, img_bgr: np.ndarray) -> np.ndarray:
        """Chạy nhanh 3 bước (khử nhiễu -> tăng tương phản -> resize), trả về ảnh BGR uint8."""
        x = self.apply_denoise(img_bgr)
        x = self.apply_contrast(x)
        x = self.apply_resize(x)
        return x

    def process(
        self,
        img_bgr: np.ndarray,
        return_steps: bool = True,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """
        Chạy toàn bộ chuỗi tiền xử lý trên một ảnh biển báo (BGR).

        Trả về:
            (model_input, steps_dict) — trong đó `steps_dict` chứa các ảnh trung gian:
            `'original'`, `'denoised'`, `'enhanced'`, `'resized'`, `'normalized'`.
        """
        steps: dict[str, np.ndarray] = {}
        if return_steps:
            steps["original"] = img_bgr.copy()

        denoised = self.apply_denoise(img_bgr)
        if return_steps:
            steps["denoised"] = denoised.copy()

        enhanced = self.apply_contrast(denoised)
        if return_steps:
            steps["enhanced"] = enhanced.copy()

        resized = self.apply_resize(enhanced)
        if return_steps:
            steps["resized"] = resized.copy()

        model_input, normalized_vis = self.apply_normalize(resized)
        if return_steps:
            steps["normalized"] = normalized_vis

        return model_input, steps


# =============================================================================
# HÀM XUẤT BỘ ẢNH MINH HỌA TRƯỚC / SAU TIỀN XỬ LÝ CHO BÁO CÁO
# =============================================================================


def export_preprocessing_report_figures(
    sample_img_bgr: np.ndarray,
    config: dict[str, Any],
    figures_dir: str | Path,
    dim_sample_bgr: np.ndarray | None = None,
) -> dict[str, Path]:
    """
    Xuất 3 hình minh họa trực quan trước/sau các kỹ thuật tiền xử lý cho Chương 2 & Chương 4:
      - `fig_2_1_denoise_comparison.png`: Gốc (+ nhiễu nhẹ minh họa) vs Gaussian vs Median vs Bilateral
      - `fig_2_2_contrast_comparison.png`: Gốc tối/ngược sáng vs HistEq vs CLAHE (LAB/YCrCb/HSV) + histogram kênh L
      - `fig_2_3_preprocessing_pipeline_steps.png`: Toàn bộ chuỗi trung gian (Original -> Denoised -> CLAHE -> Resized -> Normalized)
    """
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    # --- Hình 2.1: So sánh các bộ lọc khử nhiễu ---
    base_vis = cv2.resize(sample_img_bgr, (224, 224), interpolation=cv2.INTER_CUBIC)
    rng = np.random.default_rng(42)
    noisy = np.clip(
        base_vis.astype(np.float32) + rng.normal(0, 14.0, size=base_vis.shape), 0, 255
    ).astype(np.uint8)

    denoise_variants = [("Ảnh gốc (phóng 224×224)", base_vis), ("Ảnh có nhiễu Gaussian (σ=14)", noisy)]
    for method, label in [
        ("gaussian", "Gaussian Blur (3×3)"),
        ("median", "Median Blur (3×3)"),
        ("bilateral", "Bilateral Filter (d=5) [Chọn]"),
    ]:
        cfg_tmp = deepcopy(config)
        cfg_tmp["preprocessing"]["denoise"]["enabled"] = True
        cfg_tmp["preprocessing"]["denoise"]["method"] = method
        pre_tmp = Preprocessor(cfg_tmp, model_type="mobilenetv2")
        denoise_variants.append((label, pre_tmp.apply_denoise(noisy)))

    fig, axes = plt.subplots(1, len(denoise_variants), figsize=(16, 3.6))
    for ax, (title, im_bgr) in zip(axes, denoise_variants):
        ax.imshow(cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=9.5)
        ax.axis("off")
    fig.suptitle(
        "So sánh kỹ thuật khử nhiễu: Bilateral Filter bảo toàn cạnh viền & ký hiệu biển báo tốt nhất",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    p1 = out_dir / "fig_2_1_denoise_comparison.png"
    fig.savefig(p1, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved["denoise"] = p1

    # --- Hình 2.2: So sánh tăng tương phản (HistEq vs CLAHE trên LAB / YCrCb / HSV) + Histogram ---
    contrast_src = dim_sample_bgr if dim_sample_bgr is not None else np.clip(
        base_vis.astype(np.float32) * 0.55 + 15.0, 0, 255
    ).astype(np.uint8)
    contrast_src = cv2.resize(contrast_src, (224, 224), interpolation=cv2.INTER_CUBIC)

    contrast_variants = [("Ảnh thiếu sáng gốc", contrast_src)]
    for method, cs, label in [
        ("hist_eq", "LAB", "Hist. Equalization (LAB-L)"),
        ("clahe", "LAB", "CLAHE (LAB-L) [Chọn]"),
        ("clahe", "YCrCb", "CLAHE (YCrCb-Y)"),
        ("clahe", "HSV", "CLAHE (HSV-V)"),
    ]:
        cfg_tmp = deepcopy(config)
        cfg_tmp["preprocessing"]["contrast"]["enabled"] = True
        cfg_tmp["preprocessing"]["contrast"]["method"] = method
        cfg_tmp["preprocessing"]["contrast"]["color_space"] = cs
        pre_tmp = Preprocessor(cfg_tmp, model_type="mobilenetv2")
        contrast_variants.append((label, pre_tmp.apply_contrast(contrast_src)))

    fig, axes = plt.subplots(2, len(contrast_variants), figsize=(16, 6.0))
    for idx, (title, im_bgr) in enumerate(contrast_variants):
        axes[0, idx].imshow(cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB))
        axes[0, idx].set_title(title, fontsize=9.5)
        axes[0, idx].axis("off")

        l_chan = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
        axes[1, idx].hist(l_chan.ravel(), bins=32, range=(0, 256), color="#1f77b4", alpha=0.8)
        axes[1, idx].set_xlim(0, 255)
        axes[1, idx].set_xlabel("Cường độ kênh L", fontsize=8)
        if idx == 0:
            axes[1, idx].set_ylabel("Số điểm ảnh", fontsize=8.5)
        axes[1, idx].grid(True, linestyle=":", alpha=0.4)

    fig.suptitle(
        "So sánh tăng tương phản trên kênh độ sáng và phân bố histogram kênh L (LAB)",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    p2 = out_dir / "fig_2_2_contrast_comparison.png"
    fig.savefig(p2, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved["contrast"] = p2

    # --- Hình 2.3: Minh họa chuỗi bước tiền xử lý đầy đủ (cho M2/M3 và M1) ---
    pre_cnn = Preprocessor(config, model_type="mobilenetv2")
    _, steps_cnn = pre_cnn.process(sample_img_bgr, return_steps=True)
    pre_hog = Preprocessor(config, model_type="hog_svm")
    _, steps_hog = pre_hog.process(sample_img_bgr, return_steps=True)

    step_keys = [
        ("original", "1. Ảnh gốc crop"),
        ("denoised", "2. Khử nhiễu (Bilateral)"),
        ("enhanced", "3. Tăng tương phản (CLAHE)"),
        ("resized", "4. Resize chuẩn"),
        ("normalized", "5. Chuẩn hóa đầu vào"),
    ]
    fig, axes = plt.subplots(2, len(step_keys), figsize=(16, 6.2))
    for row_idx, (row_label, steps_dict) in enumerate(
        [("M2/M3 (CNN — 224×224)", steps_cnn), ("M1 (HOG+SVM — 64×64)", steps_hog)]
    ):
        for col_idx, (k, title) in enumerate(step_keys):
            im_bgr = steps_dict[k]
            axes[row_idx, col_idx].imshow(cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB))
            if row_idx == 0:
                axes[row_idx, col_idx].set_title(title, fontsize=9.5, fontweight="bold")
            axes[row_idx, col_idx].set_xlabel(f"{im_bgr.shape[1]}×{im_bgr.shape[0]}", fontsize=8.5)
            axes[row_idx, col_idx].set_xticks([])
            axes[row_idx, col_idx].set_yticks([])
            if col_idx == 0:
                axes[row_idx, col_idx].set_ylabel(row_label, fontsize=9.5, fontweight="bold")

    fig.suptitle(
        "Minh họa chuỗi bước tiền xử lý và ảnh trung gian (steps_dict) cho M1, M2, M3",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    p3 = out_dir / "fig_2_3_preprocessing_pipeline_steps.png"
    fig.savefig(p3, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved["pipeline_steps"] = p3

    return saved


def run_export_stage2_figures(config_path: str | Path = "configs/config.yaml") -> dict[str, Path]:
    """Xuất toàn bộ 4 hình minh họa Tiền xử lý & Augmentation (fig_2_1 .. fig_2_4) từ ảnh thật đã crop."""
    import pandas as pd

    from src.data.augment import export_augmentation_report_figure
    from src.utils import load_config, read_image_bgr, resolve_path

    cfg = load_config(config_path)
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    df_meta = pd.read_csv(processed_dir / "metadata.csv")
    df_meta["min_side"] = df_meta[["crop_w", "crop_h"]].min(axis=1)

    # Chọn 1 ảnh rõ nét (ưu tiên biển giới hạn tốc độ 40/50/60) cho minh họa khử nhiễu & chuỗi tiền xử lý
    speed_rows = df_meta[df_meta["class_id"].isin([38, 39, 41])].sort_values(
        "min_side", ascending=False
    )
    sample_row = (
        speed_rows.iloc[0]
        if not speed_rows.empty
        else df_meta.sort_values("min_side", ascending=False).iloc[0]
    )
    sample_img = read_image_bgr(processed_dir / sample_row["crop_relpath"])

    # Tìm 1 ảnh thiếu sáng thực tế (độ sáng trung bình kênh L thấp, kích thước >= 45 px) cho minh họa CLAHE
    dim_candidates = df_meta[df_meta["min_side"] >= 45].head(400)
    dim_img = None
    lowest_l = 999.0
    for rel in dim_candidates["crop_relpath"]:
        im = read_image_bgr(processed_dir / rel)
        mean_l = float(cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[:, :, 0].mean())
        if 25.0 <= mean_l < lowest_l:
            lowest_l = mean_l
            dim_img = im

    saved = export_preprocessing_report_figures(
        sample_img_bgr=sample_img,
        config=cfg,
        figures_dir=figures_dir,
        dim_sample_bgr=dim_img,
    )

    # Chọn biển [7] Cấm rẽ trái rõ nét cho minh họa Augmentation an toàn & lỗi lật ngang
    left_rows = df_meta[df_meta["class_id"] == 7].sort_values("min_side", ascending=False)
    left_img = (
        read_image_bgr(processed_dir / left_rows.iloc[0]["crop_relpath"])
        if not left_rows.empty
        else sample_img
    )
    saved["augmentation"] = export_augmentation_report_figure(
        directional_sign_bgr=left_img,
        aug_config=cfg["augmentation"],
        save_path=figures_dir / "fig_2_4_safe_augmentation_examples.png",
        sign_title="Cấm rẽ trái",
    )
    return saved


if __name__ == "__main__":
    paths = run_export_stage2_figures()
    for name, p in paths.items():
        print(f"Đã xuất [{name}]: {p}")

