"""
Mô-đun tăng cường dữ liệu an toàn cho biển báo giao thông Việt Nam (`src/data/augment.py`).

Nguyên tắc BẮT BUỘC:
1. CHỈ áp dụng cho tập huấn luyện (`train`), tuyệt đối KHÔNG áp dụng cho `val` và `test`.
2. TUYỆT ĐỐI KHÔNG dùng lật ngang (`horizontal_flip`), vì lật ngang sẽ biến đổi sai
   ý nghĩa giao thông (ví dụ: "Cấm rẽ trái" -> "Cấm rẽ phải", "Đường bị thu hẹp bên trái"
   -> "Đường bị thu hẹp bên phải", "Phải đi vòng sang bên phải" -> ngược chiều).
3. Hỗ trợ đồng thời:
   - Biến đổi ngẫu nhiên tức thời (on-the-fly) khi huấn luyện CNN (`TrafficSignAugmenter`).
   - Oversampling có kiểm soát cho các lớp thiểu số (giúp giữ đủ 52 lớp kể cả lớp 3–11 mẫu).
   - Xuất hình minh họa `fig_2_4_safe_augmentation_examples.png` phục vụ Chương 2 & 4 báo cáo.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


class TrafficSignAugmenter:
    """Bộ tăng cường dữ liệu an toàn cho biển báo giao thông (không lật ngang)."""

    def __init__(self, aug_config: dict[str, Any], seed: int | None = None) -> None:
        if aug_config.get("horizontal_flip", False):
            raise ValueError(
                "KHÔNG ĐƯỢC bật `horizontal_flip=True` cho bài toán biển báo giao thông "
                "(lật ngang làm biến dạng ý nghĩa Cấm rẽ trái <-> Cấm rẽ phải)!"
            )

        self.enabled = bool(aug_config.get("enabled", True))
        self.rotation_deg = float(aug_config.get("rotation_deg", 15.0))
        self.shift_ratio = float(aug_config.get("shift_ratio", 0.10))
        zoom_range = aug_config.get("zoom_range", [0.90, 1.10])
        self.zoom_min, self.zoom_max = float(zoom_range[0]), float(zoom_range[1])

        bright_range = aug_config.get("brightness_range", [0.75, 1.25])
        self.bright_min, self.bright_max = float(bright_range[0]), float(bright_range[1])

        contrast_range = aug_config.get("contrast_range", [0.80, 1.20])
        self.contrast_min, self.contrast_max = float(contrast_range[0]), float(contrast_range[1])

        self.blur_prob = float(aug_config.get("blur_prob", 0.25))
        self.noise_prob = float(aug_config.get("noise_prob", 0.25))
        self.noise_std = float(aug_config.get("noise_std", 8.0))
        self.rng = np.random.default_rng(seed)

    def __call__(self, img_bgr: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        """Áp dụng tổ hợp biến đổi hình học + quang học an toàn lên ảnh BGR uint8."""
        if not self.enabled:
            return img_bgr

        g = rng if rng is not None else self.rng
        h, w = img_bgr.shape[:2]

        # 1. Biến đổi hình học (xoay ±15°, zoom 0.9–1.1, dịch chuyển ±10%) — KHÔNG lật ngang
        angle = float(g.uniform(-self.rotation_deg, self.rotation_deg))
        scale = float(g.uniform(self.zoom_min, self.zoom_max))
        tx = float(g.uniform(-self.shift_ratio, self.shift_ratio) * w)
        ty = float(g.uniform(-self.shift_ratio, self.shift_ratio) * h)

        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty

        out = cv2.warpAffine(
            img_bgr,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

        # 2. Thay đổi độ sáng & độ tương phản (mô phỏng nắng gắt, bóng râm, ngược sáng)
        alpha = float(g.uniform(self.contrast_min, self.contrast_max))
        beta_scale = float(g.uniform(self.bright_min, self.bright_max))
        out_f = out.astype(np.float32)
        mean_val = float(out_f.mean())
        out_f = (out_f - mean_val) * alpha + mean_val * beta_scale

        # 3. Thêm nhiễu Gaussian nhẹ (mô phỏng nhiễu cảm biến camera thiếu sáng)
        if g.random() < self.noise_prob:
            sigma = float(g.uniform(2.0, self.noise_std))
            out_f = out_f + g.normal(0.0, sigma, size=out_f.shape)

        out = np.clip(out_f, 0.0, 255.0).astype(np.uint8)

        # 4. Làm mờ nhẹ (mô phỏng rung lắc camera khi xe đang chạy)
        if g.random() < self.blur_prob:
            ksize = int(g.choice([3, 5]))
            out = cv2.GaussianBlur(out, (ksize, ksize), 0)

        return out


def build_oversampled_train_indices(
    labels: list[int] | np.ndarray,
    min_per_class: int = 30,
    seed: int = 42,
) -> tuple[list[int], list[bool]]:
    """
    Tạo danh sách chỉ số mẫu đã oversampling cho các lớp thiểu số trên tập TRAIN.

    Với mỗi lớp có số mẫu gốc `n < min_per_class`, giữ nguyên `n` mẫu gốc (`is_extra=False`)
    và chọn lặp có hoàn lại thêm `(min_per_class - n)` chỉ số (`is_extra=True`) để áp dụng
    `TrafficSignAugmenter` mạnh khi nạp dữ liệu, bảo đảm mô hình không bỏ qua lớp hiếm
    như `[44] Nguy hiểm khác` hay `[51]`.

    Trả về:
        `(indices, is_extra_flags)` có cùng độ dài và đã xáo trộn với `seed`.
    """
    rng = np.random.default_rng(seed)
    labels_arr = np.asarray(labels, dtype=np.int64)
    all_indices: list[int] = []
    all_extra: list[bool] = []

    for cid in np.unique(labels_arr):
        cls_idx = np.where(labels_arr == cid)[0]
        # Giữ đủ tất cả mẫu gốc của lớp
        for idx in cls_idx:
            all_indices.append(int(idx))
            all_extra.append(False)

        # Nếu lớp thiểu số (< min_per_class), sinh thêm chỉ số để augment
        if len(cls_idx) < min_per_class:
            need = min_per_class - len(cls_idx)
            chosen = rng.choice(cls_idx, size=need, replace=True)
            for idx in chosen:
                all_indices.append(int(idx))
                all_extra.append(True)

    # Xáo trộn toàn bộ với seed cố định
    perm = rng.permutation(len(all_indices))
    shuffled_indices = [all_indices[int(i)] for i in perm]
    shuffled_extra = [all_extra[int(i)] for i in perm]
    return shuffled_indices, shuffled_extra


def export_augmentation_report_figure(
    directional_sign_bgr: np.ndarray,
    aug_config: dict[str, Any],
    save_path: str | Path,
    sign_title: str = "Cấm rẽ trái",
) -> Path:
    """
    Xuất Hình 2.4 minh họa:
    - 1 ảnh gốc + 6 biến thể augmentation AN TOÀN (xoay, dịch, zoom, sáng, mờ, nhiễu)
    - 1 ô cảnh báo minh họa TẠI SAO KHÔNG DÙNG LẬT NGANG (biến 'Cấm rẽ trái' thành 'Cấm rẽ phải'!).
    """
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    base = cv2.resize(directional_sign_bgr, (192, 192), interpolation=cv2.INTER_CUBIC)
    augmenter = TrafficSignAugmenter(aug_config, seed=42)

    fig, axes = plt.subplots(2, 4, figsize=(13.5, 7.0))
    axes_flat = axes.ravel()

    # Ô 0: Ảnh gốc
    axes_flat[0].imshow(cv2.cvtColor(base, cv2.COLOR_BGR2RGB))
    axes_flat[0].set_title(f"Ảnh gốc ({sign_title})", fontsize=9.5, fontweight="bold")
    axes_flat[0].axis("off")

    # Ô 1..6: 6 biến thể an toàn
    for i in range(1, 7):
        aug_im = augmenter(base)
        axes_flat[i].imshow(cv2.cvtColor(aug_im, cv2.COLOR_BGR2RGB))
        axes_flat[i].set_title(f"Augment an toàn #{i}", fontsize=9.5, color="#1b5e20")
        axes_flat[i].axis("off")

    # Ô 7: Minh họa LỖI NGHIÊM TRỌNG nếu lật ngang (Horizontal Flip)
    flipped = cv2.flip(base, 1)
    axes_flat[7].imshow(cv2.cvtColor(flipped, cv2.COLOR_BGR2RGB))
    axes_flat[7].set_title("KHÔNG DÙNG: Lật ngang\n(Sai nhãn: thành 'Cấm rẽ phải'!)", fontsize=9, fontweight="bold", color="#c62828")
    for spine in axes_flat[7].spines.values():
        spine.set_edgecolor("#c62828")
        spine.set_linewidth(3.0)
    axes_flat[7].set_xticks([])
    axes_flat[7].set_yticks([])

    fig.suptitle(
        "Minh họa Augmentation an toàn cho tập Train và lý do cấm dùng Horizontal Flip",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path
