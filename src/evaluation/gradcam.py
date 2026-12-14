"""
Trực quan hóa vùng ảnh mô hình CNN chú ý bằng Grad-CAM (Selvaraju et al., ICCV 2017)
cho M2 (ResNet50 — tầng `conv5_block3_out`) và M3 (MobileNetV2 — tầng `out_relu`).

Dùng chung cho cả:
  - Báo cáo Chương 5 (`export_gradcam_report_grid` -> `fig_5_8_gradcam_comparison.png`)
  - Ứng dụng Demo Web App FastAPI (`app/main.py` — endpoint `/api/predict` & `/api/compare`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf


def compute_gradcam_heatmap(
    model: tf.keras.Model,
    img_preprocessed: np.ndarray,
    last_conv_layer_name: str,
    class_index: int | None = None,
) -> np.ndarray:
    """
    Tính bản đồ nhiệt Grad-CAM chuẩn hóa trong [0, 1] (shape H_conv × W_conv).

    Tham số:
        model: Mô hình Keras (ResNet50 hoặc MobileNetV2 với tầng conv ở top-level).
        img_preprocessed: Ảnh float32 đã qua `Preprocessor` (shape H×W×3).
        last_conv_layer_name: Tên tầng tích chập cuối (`conv5_block3_out` / `out_relu`).
        class_index: Chỉ số lớp mục tiêu; nếu None sẽ tự lấy lớp có xác suất cao nhất.
    """
    conv_layer = model.get_layer(last_conv_layer_name)
    last_layer = model.layers[-1]
    use_pre_softmax_logits = isinstance(last_layer, tf.keras.layers.Dense) and hasattr(
        last_layer, "kernel"
    )

    if use_pre_softmax_logits:
        # Tính gradient theo logit TRƯỚC softmax để tránh bão hòa (grad -> 0) khi confidence = 100%
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[conv_layer.output, last_layer.input, model.output],
        )
    else:
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[conv_layer.output, model.output],
        )

    batch = tf.cast(np.expand_dims(img_preprocessed, axis=0), tf.float32)

    with tf.GradientTape() as tape:
        if use_pre_softmax_logits:
            conv_outputs, dense_in, predictions = grad_model(batch, training=False)
            if isinstance(predictions, (list, tuple)):
                predictions = predictions[0]
            if class_index is None:
                class_index = int(tf.argmax(predictions[0]).numpy())
            logits = tf.matmul(dense_in, last_layer.kernel)
            if last_layer.use_bias:
                logits = logits + last_layer.bias
            class_channel = logits[:, class_index]
        else:
            conv_outputs, predictions = grad_model(batch, training=False)
            if isinstance(predictions, (list, tuple)):
                predictions = predictions[0]
            if class_index is None:
                class_index = int(tf.argmax(predictions[0]).numpy())
            class_channel = predictions[:, class_index]

    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        return np.zeros((conv_outputs.shape[1], conv_outputs.shape[2]), dtype=np.float32)

    # Trọng số từng bản đồ đặc trưng bằng Global Average Pooling theo không gian (H, W)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_out = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_out * pooled_grads, axis=-1)

    # Giữ phần đóng góp dương (ReLU) và chuẩn hóa về [0, 1]
    heatmap = tf.nn.relu(heatmap)
    max_val = float(tf.reduce_max(heatmap).numpy())
    if max_val > 1e-8:
        heatmap = heatmap / max_val
    return heatmap.numpy().astype(np.float32)


def overlay_gradcam_on_image(
    img_bgr: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Phủ bản đồ nhiệt Grad-CAM (bảng màu JET) lên ảnh biển báo BGR."""
    h, w = img_bgr.shape[:2]
    hm_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_CUBIC)
    hm_uint8 = np.uint8(np.clip(hm_resized * 255.0, 0, 255))
    hm_color = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
    blended = cv2.addWeighted(img_bgr, 1.0 - alpha, hm_color, alpha, 0)
    return blended


def export_gradcam_report_grid(
    sample_images_bgr: list[np.ndarray],
    sample_true_names: list[str],
    config: dict[str, Any],
    resnet_clf: Any | None,
    mobilenet_clf: Any | None,
    save_path: str | Path,
) -> Path:
    """
    Xuất Hình 5.8 so sánh vùng ảnh chú ý (Grad-CAM) của M2 (ResNet50) và M3 (MobileNetV2)
    trên các ảnh biển báo đại diện.
    """
    from src.preprocessing import Preprocessor

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cols = 1 + (1 if resnet_clf is not None else 0) + (1 if mobilenet_clf is not None else 0)
    rows = len(sample_images_bgr)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.2 * rows))
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)
    if cols == 1:
        axes = np.expand_dims(axes, axis=1)

    pre_res = Preprocessor(config, "resnet50") if resnet_clf is not None else None
    pre_mob = Preprocessor(config, "mobilenetv2") if mobilenet_clf is not None else None

    for r, (img_bgr, true_name) in enumerate(zip(sample_images_bgr, sample_true_names)):
        base_224 = cv2.resize(img_bgr, (224, 224), interpolation=cv2.INTER_CUBIC)
        c = 0
        axes[r, c].imshow(cv2.cvtColor(base_224, cv2.COLOR_BGR2RGB))
        short_true = true_name if len(true_name) <= 28 else true_name[:26] + "…"
        axes[r, c].set_title(f"Ảnh gốc\n({short_true})", fontsize=8.5)
        axes[r, c].axis("off")

        if resnet_clf is not None and pre_res is not None:
            c += 1
            x_res, steps_res = pre_res.process(img_bgr, return_steps=True)
            pred_res = resnet_clf.predict(x_res)
            model_r, layer_r = resnet_clf.get_gradcam_model_and_layer()
            hm_r = compute_gradcam_heatmap(model_r, x_res, layer_r, class_index=pred_res.label_id)
            ov_r = overlay_gradcam_on_image(steps_res["resized"], hm_r, alpha=0.45)
            axes[r, c].imshow(cv2.cvtColor(ov_r, cv2.COLOR_BGR2RGB))
            axes[r, c].set_title(
                f"M2 ResNet50 Grad-CAM\nID:{pred_res.label_id} ({pred_res.confidence*100:.1f}%)",
                fontsize=8.5,
            )
            axes[r, c].axis("off")

        if mobilenet_clf is not None and pre_mob is not None:
            c += 1
            x_mob, steps_mob = pre_mob.process(img_bgr, return_steps=True)
            pred_mob = mobilenet_clf.predict(x_mob)
            model_m, layer_m = mobilenet_clf.get_gradcam_model_and_layer()
            hm_m = compute_gradcam_heatmap(model_m, x_mob, layer_m, class_index=pred_mob.label_id)
            ov_m = overlay_gradcam_on_image(steps_mob["resized"], hm_m, alpha=0.45)
            axes[r, c].imshow(cv2.cvtColor(ov_m, cv2.COLOR_BGR2RGB))
            axes[r, c].set_title(
                f"M3 MobileNetV2 Grad-CAM\nID:{pred_mob.label_id} ({pred_mob.confidence*100:.1f}%)",
                fontsize=8.5,
            )
            axes[r, c].axis("off")

    fig.suptitle(
        "Trực quan hóa vùng ảnh mô hình chú ý bằng Grad-CAM (M2 ResNet50 vs M3 MobileNetV2)",
        fontsize=12,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out_path
