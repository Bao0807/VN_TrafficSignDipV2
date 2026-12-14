"""
Mô hình M2: ResNet50 (pretrained ImageNet từ `tf.keras.applications.ResNet50`).

Thiết kế đúng chuẩn yêu cầu:
- Giữ nguyên hoàn toàn backbone `tf.keras.applications.ResNet50(include_top=False, weights="imagenet")`
  (dùng kết nối tắt Skip Connection / Residual Block — He et al., CVPR 2016).
- Chỉ gắn đầu phân loại chuẩn:
    GlobalAveragePooling2D -> Dropout -> Dense(num_classes, activation="softmax")
- Nối trực tiếp vào `backbone.input` và `backbone.output` (không lồng sub-model) để:
    1. Đóng băng / mở khóa các tầng cuối trong Fine-tune 2 giai đoạn rõ ràng, dễ giải thích.
    2. Tính Grad-CAM trên tầng tích chập cuối `conv5_block3_out` trơn tru trên Keras 3.
    3. Lưu/nạp định dạng `.keras` ổn định giữa Google Colab và Windows CPU.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from src.pipeline import BaseClassifier, Prediction
from src.utils import resolve_path


def build_resnet50_model(
    num_classes: int,
    input_shape: tuple[int, int, int] = (224, 224, 3),
    dropout_rate: float = 0.30,
    weights: str | None = "imagenet",
) -> tf.keras.Model:
    """
    Khởi tạo mô hình M2 (ResNet50 + đầu phân loại chuẩn) từ `tf.keras.applications.ResNet50`.
    Mặc định đóng băng toàn bộ backbone để sẵn sàng cho Giai đoạn 1 (Feature Extraction).
    """
    backbone = tf.keras.applications.ResNet50(
        include_top=False,
        weights=weights,
        input_shape=input_shape,
    )
    # Giai đoạn 1: đóng băng toàn bộ trọng số backbone pretrained ImageNet
    for layer in backbone.layers:
        layer.trainable = False

    x = tf.keras.layers.GlobalAveragePooling2D(name="head_gap")(backbone.output)
    x = tf.keras.layers.Dropout(dropout_rate, name="head_dropout")(x)
    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="head_predictions",
    )(x)

    model = tf.keras.Model(
        inputs=backbone.input,
        outputs=outputs,
        name="M2_ResNet50_TrafficSign",
    )
    return model


class ResNet50Classifier(BaseClassifier):
    """Bộ phân loại biển báo M2 sử dụng trọng số `.keras` của ResNet50."""

    def __init__(
        self,
        config: dict[str, Any],
        classes_map: dict[int, dict[str, Any]],
        weights_path: str | Path | None = None,
    ) -> None:
        self.config = config
        self.classes_map = classes_map
        self.model_cfg = config["models"]["resnet50"]
        self.top_k = int(config["pipeline"].get("top_k", 3))
        self.last_conv_layer_name = str(self.model_cfg.get("last_conv_layer", "conv5_block3_out"))

        w_path = resolve_path(
            weights_path if weights_path is not None else self.model_cfg["weights_path"]
        )
        if not w_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy trọng số M2 (ResNet50) tại: {w_path}. "
                "Hãy huấn luyện bằng notebooks/04_train_resnet50.ipynb trên Colab rồi tải file .keras về thư mục weights/."
            )

        self.model: tf.keras.Model = tf.keras.models.load_model(str(w_path), compile=False)
        img_w, img_h = config["preprocessing"]["image_sizes"]["resnet50"]
        sig = [tf.TensorSpec(shape=[None, int(img_h), int(img_w), 3], dtype=tf.float32)]
        self._infer_fn = tf.function(lambda x: self.model(x, training=False), input_signature=sig)
        # Biên dịch đồ thị trước 1 lần để lượt suy luận đầu tiên cũng đạt ~50 ms trên CPU
        self._infer_fn(tf.zeros((1, int(img_h), int(img_w), 3), dtype=tf.float32))

    def predict(self, img: np.ndarray) -> Prediction:
        """Nhận ảnh đã qua `Preprocessor` (224×224, resnet50.preprocess_input) và trả về Prediction."""
        batch = tf.convert_to_tensor(np.expand_dims(img.astype(np.float32), axis=0), dtype=tf.float32)
        probs = self._infer_fn(batch).numpy()[0]

        order = np.argsort(probs)[::-1]
        k = min(self.top_k, len(order))

        top_k_list: list[dict[str, Any]] = []
        for idx in order[:k]:
            cid = int(idx)
            info = self.classes_map.get(cid, {})
            top_k_list.append(
                {
                    "label_id": cid,
                    "label_name": str(info.get("name", f"Lớp {cid}")),
                    "group_name": str(info.get("group", "Khác")),
                    "confidence": round(float(probs[cid]), 4),
                }
            )

        best = top_k_list[0]
        return Prediction(
            label_id=best["label_id"],
            label_name=best["label_name"],
            group_name=best["group_name"],
            confidence=best["confidence"],
            top_k=top_k_list,
        )

    def get_gradcam_model_and_layer(self) -> tuple[tf.keras.Model, str]:
        """Trả về `(keras_model, last_conv_layer_name)` phục vụ mô-đun Grad-CAM."""
        return self.model, self.last_conv_layer_name
