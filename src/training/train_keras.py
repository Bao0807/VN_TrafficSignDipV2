"""
Bộ huấn luyện dùng chung cho hai mô hình Deep Learning chuẩn:
  - M2: ResNet50 (`tf.keras.applications.ResNet50`)
  - M3: MobileNetV2 (`tf.keras.applications.MobileNetV2`)

Các chức năng chính của quy trình huấn luyện:
1. Quy trình Fine-tune 2 giai đoạn chuẩn:
   - Giai đoạn 1 (Feature Extraction): đóng băng toàn bộ backbone, chỉ train đầu phân loại
     (`GlobalAveragePooling2D -> Dropout -> Dense softmax`) với learning rate lớn hơn (`1e-3`).
   - Giai đoạn 2 (Fine-tuning): mở khóa `unfreeze_last_n_layers` tầng cuối của backbone
     (giữ đóng băng các tầng `BatchNormalization` để ổn định thống kê trung bình/phương sai),
     huấn luyện tiếp với learning rate nhỏ (`5e-5`).
2. Hỗ trợ cờ thực nghiệm linh hoạt cho So sánh bản gốc vs cải tiến & Nghiên cứu triệt tiêu (Ablation):
   - Bản mặc định (Baseline): không khử nhiễu, không CLAHE, không augmentation, không class weight,
     chỉ chạy Giai đoạn 1 (đóng băng backbone).
   - Bản cải tiến đầy đủ: Bilateral + CLAHE + Augmentation an toàn (không lật ngang)
     + Oversampling lớp thiểu số + Class Weight + Fine-tune 2 giai đoạn.
   - Tự động lưu checkpoint cuối GĐ1 (`*_stage1_only.keras`) để dùng trực tiếp cho ablation
     "bỏ fine-tune GĐ2" mà không cần train lại.
3. Cache toàn bộ ảnh crop nhỏ (~35 MB) vào RAM để tốc độ huấn luyện GPU đạt tối đa.
4. Lưu checkpoint tự động sau mỗi epoch cải thiện (`ModelCheckpoint`), hỗ trợ **resume**
   khi Google Colab bị ngắt kết nối; xuất `history.json` và biểu đồ loss/accuracy train & val.
"""

from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf

from src.classifiers.mobilenetv2 import build_mobilenetv2_model
from src.classifiers.resnet50 import build_resnet50_model
from src.data.augment import TrafficSignAugmenter, build_oversampled_train_indices
from src.preprocessing import Preprocessor
from src.utils import load_classes, load_config, read_image_bgr, resolve_path, set_global_seed


class TrafficSignDatasetSequence(tf.keras.utils.PyDataset):
    """
    Bộ nạp dữ liệu theo batch tương thích Keras 3 (`PyDataset`):
    - Cache ảnh BGR crop gốc trong RAM (chỉ ~35 MB cho toàn bộ dataset) -> loại bỏ tắc nghẽn I/O đĩa.
    - Tập Train: áp dụng oversampling lớp thiểu số + `TrafficSignAugmenter` (không lật ngang)
      -> `Preprocessor` (khử nhiễu, CLAHE, resize 224×224, `preprocess_input` chuẩn Keras).
    - Tập Val/Test: không augment, chỉ chạy `Preprocessor` thuần túy.
    """

    def __init__(
        self,
        images_bgr: list[np.ndarray],
        labels: list[int],
        preprocessor: Preprocessor,
        batch_size: int = 32,
        shuffle: bool = False,
        augmenter: TrafficSignAugmenter | None = None,
        oversample_min_per_class: int = 0,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.images_bgr = images_bgr
        self.labels = np.asarray(labels, dtype=np.int32)
        self.preprocessor = preprocessor
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.augmenter = augmenter
        self.oversample_min_per_class = int(oversample_min_per_class)
        self.seed = seed
        self.epoch = 0

        self._rebuild_epoch_indices()

    def _rebuild_epoch_indices(self) -> None:
        epoch_seed = self.seed + self.epoch * 997
        if self.augmenter is not None and self.oversample_min_per_class > 0:
            self.indices, self.is_extra = build_oversampled_train_indices(
                labels=self.labels,
                min_per_class=self.oversample_min_per_class,
                seed=epoch_seed,
            )
        else:
            self.indices = list(range(len(self.labels)))
            self.is_extra = [False] * len(self.labels)
            if self.shuffle:
                rng = np.random.default_rng(epoch_seed)
                perm = rng.permutation(len(self.indices))
                self.indices = [self.indices[int(i)] for i in perm]

    def __len__(self) -> int:
        return math.ceil(len(self.indices) / self.batch_size)

    def __getitem__(self, batch_idx: int) -> tuple[np.ndarray, np.ndarray]:
        start = batch_idx * self.batch_size
        end = min(start + self.batch_size, len(self.indices))
        batch_indices = self.indices[start:end]
        batch_extra = self.is_extra[start:end]

        rng = np.random.default_rng(self.seed + self.epoch * 100003 + batch_idx * 31)
        xs: list[np.ndarray] = []
        ys: list[int] = []

        for idx, is_extra in zip(batch_indices, batch_extra):
            img_bgr = self.images_bgr[idx]
            # Với tập train có bật augmentation: mọi mẫu bổ sung luôn augment,
            # mẫu gốc augment với xác suất 80% để mô hình vẫn thấy cả mẫu nguyên bản
            if self.augmenter is not None and (is_extra or rng.random() < 0.80):
                img_bgr = self.augmenter(img_bgr, rng=rng)
            x_norm, _ = self.preprocessor.process(img_bgr, return_steps=False)
            xs.append(x_norm)
            ys.append(int(self.labels[idx]))

        return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int32)

    def on_epoch_end(self) -> None:
        self.epoch += 1
        if self.shuffle or self.oversample_min_per_class > 0:
            self._rebuild_epoch_indices()


def _load_split_images_to_ram(
    df_split: pd.DataFrame,
    processed_dir: Path,
) -> tuple[list[np.ndarray], list[int]]:
    """Nạp toàn bộ ảnh BGR crop của 1 tập (train hoặc val) vào RAM."""
    images = [read_image_bgr(processed_dir / str(rel)) for rel in df_split["crop_relpath"].tolist()]
    labels = df_split["class_id"].astype(int).tolist()
    return images, labels


def _compute_smoothed_class_weights(
    labels: list[int],
    num_classes: int,
    oversample_min_per_class: int = 0,
    max_weight: float = 6.0,
) -> dict[int, float]:
    """
    Tính trọng số lớp cân bằng (`balanced`) có làm mượt nhẹ và cắt ngưỡng trên `max_weight`
    để vừa tăng Recall cho lớp thiểu số, vừa tránh bùng nổ gradient trên lớp siêu hiếm (3–5 mẫu).
    """
    if oversample_min_per_class > 0:
        eff_indices, _ = build_oversampled_train_indices(
            labels=labels, min_per_class=oversample_min_per_class, seed=42
        )
        eff_labels = np.asarray([labels[i] for i in eff_indices], dtype=np.int64)
    else:
        eff_labels = np.asarray(labels, dtype=np.int64)

    present = np.unique(eff_labels)
    raw_weights = compute_class_weight(class_weight="balanced", classes=present, y=eff_labels)
    weights_dict: dict[int, float] = {cid: 1.0 for cid in range(num_classes)}
    for cid, w in zip(present, raw_weights):
        # Dùng căn bậc hai nhẹ kết hợp kẹp biên [0.4, max_weight] để ổn định hội tụ Fine-tune
        weights_dict[int(cid)] = float(np.clip(math.sqrt(float(w)), 0.4, max_weight))
    return weights_dict


def _unfreeze_last_backbone_layers(model: tf.keras.Model, unfreeze_last_n: int) -> int:
    """
    Mở khóa `unfreeze_last_n` tầng cuối của backbone cho Giai đoạn 2 (Fine-tuning).
    Giữ đóng băng các tầng `BatchNormalization` (quy chuẩn chuẩn mực khi fine-tune mạng pretrained
    nhằm tránh làm lệch thống kê running_mean / running_variance của ImageNet).
    """
    head_names = {"head_gap", "head_dropout", "head_predictions"}
    backbone_layers = [layer for layer in model.layers if layer.name not in head_names]

    # Luôn giữ đầu phân loại trainable
    for layer in model.layers:
        if layer.name in head_names:
            layer.trainable = True
        else:
            layer.trainable = False

    n_unfrozen = 0
    for layer in backbone_layers[-unfreeze_last_n:]:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True
            n_unfrozen += 1
    return n_unfrozen


def _plot_training_curves(
    history_combined: dict[str, list[float]],
    stage1_epochs_ran: int,
    title: str,
    save_path: Path,
) -> None:
    """Vẽ và lưu biểu đồ Loss và Accuracy của Train/Val (đánh dấu ranh giới GĐ1 -> GĐ2)."""
    epochs = list(range(1, len(history_combined.get("loss", [])) + 1))
    if not epochs:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Accuracy
    axes[0].plot(epochs, history_combined["accuracy"], label="Train Accuracy", marker="o", markersize=3)
    axes[0].plot(epochs, history_combined["val_accuracy"], label="Val Accuracy", marker="s", markersize=3)
    if 0 < stage1_epochs_ran < len(epochs):
        axes[0].axvline(
            stage1_epochs_ran + 0.5,
            color="#d62728",
            linestyle="--",
            linewidth=1.3,
            label="Bắt đầu Fine-tune (GĐ2)",
        )
    axes[0].set_title("Độ chính xác (Accuracy)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1.03)
    axes[0].legend(loc="lower right")
    axes[0].grid(True, linestyle=":", alpha=0.5)

    # Loss
    axes[1].plot(epochs, history_combined["loss"], label="Train Loss", marker="o", markersize=3)
    axes[1].plot(epochs, history_combined["val_loss"], label="Val Loss", marker="s", markersize=3)
    if 0 < stage1_epochs_ran < len(epochs):
        axes[1].axvline(
            stage1_epochs_ran + 0.5,
            color="#d62728",
            linestyle="--",
            linewidth=1.3,
            label="Bắt đầu Fine-tune (GĐ2)",
        )
    axes[1].set_title("Hàm mất mát (Loss)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Sparse Categorical Crossentropy")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, linestyle=":", alpha=0.5)

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def train_keras_model(
    model_name: str,
    config_path: str | Path = "configs/config.yaml",
    processed_dir: str | Path | None = None,
    output_weights_path: str | Path | None = None,
    output_history_path: str | Path | None = None,
    output_figure_path: str | Path | None = None,
    experiment_tag: str = "improved",
    use_denoise: bool = True,
    use_clahe: bool = True,
    use_augmentation: bool = True,
    use_class_weight: bool = True,
    use_stage2_finetune: bool = True,
    stage1_epochs_override: int | None = None,
    stage2_epochs_override: int | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """
    Huấn luyện M2 (`resnet50`) hoặc M3 (`mobilenetv2`) với fine-tune 2 giai đoạn,
    hỗ trợ đầy đủ so sánh bản mặc định vs cải tiến và thí nghiệm ablation.
    """
    m_name = model_name.strip().lower()
    if m_name not in ("resnet50", "mobilenetv2"):
        raise ValueError(f"Chỉ hỗ trợ 'resnet50' hoặc 'mobilenetv2', nhận được: {model_name}")

    cfg = deepcopy(load_config(config_path))
    seed = int(cfg["project"].get("seed", 42))
    set_global_seed(seed)

    # Ghi đè bật/tắt tiền xử lý theo cấu hình thí nghiệm (baseline / improved / ablation)
    cfg["preprocessing"]["denoise"]["enabled"] = bool(use_denoise)
    cfg["preprocessing"]["contrast"]["enabled"] = bool(use_clahe)

    proc_dir = resolve_path(
        processed_dir if processed_dir is not None else cfg["paths"]["processed_dir"]
    )
    classes_map = load_classes(cfg["paths"]["classes_file"])
    num_classes = len(classes_map)
    m_cfg = cfg["models"][m_name]
    img_w, img_h = cfg["preprocessing"]["image_sizes"][m_name]

    # Đường dẫn lưu trọng số, history, biểu đồ
    weights_dir = resolve_path(cfg["paths"]["weights_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    weights_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    if output_weights_path is not None:
        final_weights = Path(output_weights_path)
    elif experiment_tag == "improved":
        final_weights = resolve_path(m_cfg["weights_path"])
    elif experiment_tag == "baseline_default":
        final_weights = resolve_path(m_cfg["baseline_weights_path"])
    else:
        final_weights = weights_dir / f"{m_name}_{experiment_tag}.keras"

    if output_history_path is not None:
        history_file = Path(output_history_path)
    elif experiment_tag == "improved":
        history_file = resolve_path(m_cfg["history_path"])
    elif experiment_tag == "baseline_default":
        history_file = resolve_path(m_cfg["baseline_history_path"])
    else:
        history_file = weights_dir / f"{m_name}_{experiment_tag}_history.json"

    stage1_ckpt = weights_dir / f"{m_name}_{experiment_tag}_stage1.keras"
    stage1_done_flag = weights_dir / f"{m_name}_{experiment_tag}_stage1_done.json"

    if output_figure_path is not None:
        fig_path = Path(output_figure_path)
    elif experiment_tag == "improved":
        fig_num = "5_1" if m_name == "resnet50" else "5_2"
        fig_path = figures_dir / f"fig_{fig_num}_{m_name}_training_curves.png"
    else:
        fig_path = figures_dir / f"fig_{m_name}_{experiment_tag}_curves.png"

    # Nạp dữ liệu vào RAM
    print(f"\n[{m_name.upper()} | {experiment_tag}] Đang nạp dữ liệu vào RAM từ: {proc_dir}")
    df_meta = pd.read_csv(proc_dir / "metadata.csv")
    df_train = df_meta[df_meta["split"] == "train"].reset_index(drop=True)
    df_val = df_meta[df_meta["split"] == "val"].reset_index(drop=True)

    train_imgs, train_labels = _load_split_images_to_ram(df_train, proc_dir)
    val_imgs, val_labels = _load_split_images_to_ram(df_val, proc_dir)
    print(f"  - Train: {len(train_imgs)} ảnh | Val: {len(val_imgs)} ảnh | Số lớp: {num_classes}")

    preprocessor = Preprocessor(cfg, model_type=m_name)
    augmenter = TrafficSignAugmenter(cfg["augmentation"], seed=seed) if use_augmentation else None
    oversample_min = (
        int(cfg["dataset"].get("train_oversample_min_per_class", 30)) if use_augmentation else 0
    )
    batch_size = int(m_cfg.get("batch_size", 32))

    train_seq = TrafficSignDatasetSequence(
        images_bgr=train_imgs,
        labels=train_labels,
        preprocessor=preprocessor,
        batch_size=batch_size,
        shuffle=True,
        augmenter=augmenter,
        oversample_min_per_class=oversample_min,
        seed=seed,
    )
    val_seq = TrafficSignDatasetSequence(
        images_bgr=val_imgs,
        labels=val_labels,
        preprocessor=preprocessor,
        batch_size=batch_size,
        shuffle=False,
        augmenter=None,
        oversample_min_per_class=0,
        seed=seed,
    )

    class_weight = (
        _compute_smoothed_class_weights(
            train_labels, num_classes=num_classes, oversample_min_per_class=oversample_min
        )
        if use_class_weight
        else None
    )

    # Khởi tạo mô hình chuẩn từ tf.keras.applications
    dropout = float(m_cfg.get("dropout", 0.30))
    if m_name == "resnet50":
        model = build_resnet50_model(
            num_classes=num_classes,
            input_shape=(img_h, img_w, 3),
            dropout_rate=dropout,
            weights="imagenet",
        )
    else:
        model = build_mobilenetv2_model(
            num_classes=num_classes,
            input_shape=(img_h, img_w, 3),
            dropout_rate=dropout,
            weights="imagenet",
        )

    s1_epochs = int(
        stage1_epochs_override if stage1_epochs_override is not None else m_cfg["stage1_epochs"]
    )
    s2_epochs = int(
        stage2_epochs_override if stage2_epochs_override is not None else m_cfg["stage2_epochs"]
    )
    s1_lr = float(m_cfg["stage1_lr"])
    s2_lr = float(m_cfg["stage2_lr"])
    unfreeze_n = int(m_cfg["unfreeze_last_n_layers"])
    es_patience = int(m_cfg.get("early_stopping_patience", 7))
    rlr_patience = int(m_cfg.get("reduce_lr_patience", 3))
    rlr_factor = float(m_cfg.get("reduce_lr_factor", 0.5))
    min_lr = float(m_cfg.get("min_lr", 1e-6))

    history_s1: dict[str, list[float]] = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
    history_s2: dict[str, list[float]] = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
    t_total_start = time.perf_counter()

    # =========================================================================
    # GIAI ĐOẠN 1: FEATURE EXTRACTION (ĐÓNG BĂNG TOÀN BỘ BACKBONE)
    # =========================================================================
    if resume and stage1_done_flag.exists() and stage1_ckpt.exists():
        print(f"  [Resume] Giai đoạn 1 đã hoàn tất trước đó -> nạp checkpoint: {stage1_ckpt}")
        model = tf.keras.models.load_model(str(stage1_ckpt))
        history_s1 = json.loads(stage1_done_flag.read_text(encoding="utf-8"))
    else:
        if resume and stage1_ckpt.exists():
            print(f"  [Resume] Nạp tiếp checkpoint GĐ1 trước đó: {stage1_ckpt}")
            model = tf.keras.models.load_model(str(stage1_ckpt))

        print(f"\n--- GIAI ĐOẠN 1 (Đóng băng backbone | epochs={s1_epochs}, lr={s1_lr}) ---")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=s1_lr),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        cb_s1 = [
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(stage1_ckpt),
                monitor="val_accuracy",
                mode="max",
                save_best_only=True,
                verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=rlr_factor,
                patience=rlr_patience,
                min_lr=min_lr,
                verbose=1,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=es_patience,
                restore_best_weights=True,
                verbose=1,
            ),
        ]
        h1 = model.fit(
            train_seq,
            validation_data=val_seq,
            epochs=s1_epochs,
            class_weight=class_weight,
            callbacks=cb_s1,
            verbose=1,
        )
        history_s1 = {k: [float(v) for v in vals] for k, vals in h1.history.items()}
        if not stage1_ckpt.exists():
            model.save(str(stage1_ckpt))
        stage1_done_flag.write_text(json.dumps(history_s1, indent=2), encoding="utf-8")

    # =========================================================================
    # GIAI ĐOẠN 2: FINE-TUNING (MỞ KHÓA CÁC TẦNG CUỐI BACKBONE, LR NHỎ)
    # =========================================================================
    if use_stage2_finetune and s2_epochs > 0:
        # Nạp trọng số tốt nhất của GĐ1 (hoặc checkpoint GĐ2 nếu đang resume)
        if resume and final_weights.exists():
            print(f"  [Resume] Nạp checkpoint GĐ2 hiện có để tiếp tục: {final_weights}")
            model = tf.keras.models.load_model(str(final_weights))
        elif stage1_ckpt.exists():
            model = tf.keras.models.load_model(str(stage1_ckpt))

        n_unfrozen = _unfreeze_last_backbone_layers(model, unfreeze_last_n=unfreeze_n)
        print(
            f"\n--- GIAI ĐOẠN 2 (Fine-tuning: mở khóa {n_unfrozen} tầng cuối không phải BN "
            f"| epochs={s2_epochs}, lr={s2_lr}) ---"
        )
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=s2_lr),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        cb_s2 = [
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(final_weights),
                monitor="val_accuracy",
                mode="max",
                save_best_only=True,
                verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=rlr_factor,
                patience=rlr_patience,
                min_lr=min_lr,
                verbose=1,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=es_patience,
                restore_best_weights=True,
                verbose=1,
            ),
        ]
        h2 = model.fit(
            train_seq,
            validation_data=val_seq,
            epochs=s2_epochs,
            class_weight=class_weight,
            callbacks=cb_s2,
            verbose=1,
        )
        history_s2 = {k: [float(v) for v in vals] for k, vals in h2.history.items()}
        if not final_weights.exists():
            model.save(str(final_weights))
    else:
        # Chỉ chạy GĐ1 (ví dụ bản baseline mặc định hoặc ablation không fine-tune)
        if stage1_ckpt.exists():
            model = tf.keras.models.load_model(str(stage1_ckpt))
        model.save(str(final_weights))

    # Gộp history 2 giai đoạn và đánh giá nhanh trên tập Val với trọng số tốt nhất
    best_model = tf.keras.models.load_model(str(final_weights), compile=False)
    best_model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    val_loss, val_acc = best_model.evaluate(val_seq, verbose=0)

    combined_hist: dict[str, list[float]] = {}
    for key in ("loss", "accuracy", "val_loss", "val_accuracy"):
        combined_hist[key] = list(history_s1.get(key, [])) + list(history_s2.get(key, []))

    stage1_ran = len(history_s1.get("loss", []))
    train_sec = time.perf_counter() - t_total_start
    weights_mb = final_weights.stat().st_size / (1024 * 1024)

    summary_payload: dict[str, Any] = {
        "model_name": m_name,
        "experiment_tag": experiment_tag,
        "seed": seed,
        "input_shape": [img_h, img_w, 3],
        "num_classes": num_classes,
        "total_params": int(best_model.count_params()),
        "weights_path": str(final_weights),
        "stage1_weights_path": str(stage1_ckpt),
        "weights_size_mb": round(weights_mb, 2),
        "flags": {
            "use_denoise": use_denoise,
            "use_clahe": use_clahe,
            "use_augmentation": use_augmentation,
            "use_class_weight": use_class_weight,
            "use_stage2_finetune": use_stage2_finetune,
        },
        "hyperparams": {
            "batch_size": batch_size,
            "dropout": dropout,
            "stage1_epochs_max": s1_epochs,
            "stage1_epochs_ran": stage1_ran,
            "stage1_lr": s1_lr,
            "stage2_epochs_max": s2_epochs if use_stage2_finetune else 0,
            "stage2_epochs_ran": len(history_s2.get("loss", [])),
            "stage2_lr": s2_lr if use_stage2_finetune else 0.0,
            "unfreeze_last_n_layers": unfreeze_n if use_stage2_finetune else 0,
            "optimizer": "Adam",
            "scheduler": f"ReduceLROnPlateau(factor={rlr_factor}, patience={rlr_patience})",
            "early_stopping_patience": es_patience,
        },
        "best_val_loss": round(float(val_loss), 4),
        "best_val_accuracy_pct": round(float(val_acc) * 100.0, 2),
        "train_time_sec": round(train_sec, 1),
        "history": combined_hist,
    }
    history_file.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Vẽ và lưu biểu đồ đường cong học tập
    title_str = (
        f"Đường cong huấn luyện {m_name.upper()} ({experiment_tag}) — "
        f"Val Acc tốt nhất: {summary_payload['best_val_accuracy_pct']:.2f}%"
    )
    _plot_training_curves(
        history_combined=combined_hist,
        stage1_epochs_ran=stage1_ran,
        title=title_str,
        save_path=fig_path,
    )

    print("\n" + "=" * 72)
    print(f"HOÀN TẤT HUẤN LUYỆN {m_name.upper()} ({experiment_tag})")
    print("=" * 72)
    print(f"  - Tổng số tham số      : {summary_payload['total_params']:,}")
    print(f"  - Dung lượng file      : {summary_payload['weights_size_mb']} MB")
    print(f"  - Best Val Accuracy    : {summary_payload['best_val_accuracy_pct']:.2f}%")
    print(f"  - Best Val Loss        : {summary_payload['best_val_loss']:.4f}")
    print(f"  - Thời gian huấn luyện : {summary_payload['train_time_sec']}s")
    print(f"  - File trọng số        : {final_weights}")
    print(f"  - File history.json    : {history_file}")
    print(f"  - Biểu đồ train/val    : {fig_path}")
    print("=" * 72)
    return summary_payload
