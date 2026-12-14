"""
Đầu mối duy nhất của hệ thống nhận dạng biển báo giao thông Việt Nam.

Kiến trúc mở nhưng tinh gọn (dễ lần vết khi vấn đáp):
    Ảnh BGR (từ upload, webcam hoặc khung hình video)
        -> BaseLocalizer.locate(img)      : xác định danh sách BBox chứa biển báo
        -> Crop từng BBox
        -> Preprocessor.process(crop)     : tiền xử lý + lưu ảnh trung gian từng bước
        -> BaseClassifier.predict(proc)   : phân loại biển báo + top-k + độ tin cậy
        -> PipelineResult

Để thêm Localizer hoặc Classifier mới:
    1. Tạo 1 file mới kế thừa BaseLocalizer hoặc BaseClassifier.
    2. Thêm 2 dòng `elif` trong hàm `create_localizer` hoặc `create_classifier` bên dưới.
    3. Khai báo tên và tham số tương ứng trong `configs/config.yaml`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any

import numpy as np

from src.preprocessing import Preprocessor
from src.utils import load_classes, load_config


# =============================================================================
# 1. CÁC KIỂU DỮ LIỆU ĐẦU RA GỌN GÀNG
# =============================================================================


@dataclass
class BBox:
    """Khung chữ nhật (bounding box) chứa một biển báo trên ảnh gốc (đơn vị pixel)."""

    x1: int
    y1: int
    x2: int
    y2: int
    score: float = 1.0

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    def crop(self, img: np.ndarray) -> np.ndarray:
        """Cắt vùng ảnh tương ứng với BBox, tự động kẹp tọa độ trong biên ảnh."""
        h, w = img.shape[:2]
        x1 = max(0, min(int(self.x1), w - 1))
        y1 = max(0, min(int(self.y1), h - 1))
        x2 = max(x1 + 1, min(int(self.x2), w))
        y2 = max(y1 + 1, min(int(self.y2), h))
        return img[y1:y2, x1:x2].copy()


@dataclass
class Prediction:
    """Kết quả phân loại của một biển báo."""

    label_id: int
    label_name: str
    group_name: str
    confidence: float
    top_k: list[dict[str, Any]] = field(default_factory=list)
    is_uncertain: bool = False


@dataclass
class PipelineResult:
    """Kết quả tổng hợp cho một ảnh / khung hình sau khi đi qua toàn bộ pipeline."""

    boxes: list[BBox]
    predictions: list[Prediction]
    intermediate_images: list[dict[str, np.ndarray]]
    timings_ms: dict[str, float]


# =============================================================================
# 2. HAI LỚP CƠ SỞ (ABSTRACT BASE CLASSES) CHO KIẾN TRÚC MỞ
# =============================================================================


class BaseLocalizer(ABC):
    """
    Lớp cơ sở cho bộ định vị biển báo trên ảnh.
    - Hiện tại: FullImageLocalizer (coi cả ảnh đã crop là 1 biển báo).
    - Mở rộng sau này: HSVContourLocalizer (lọc màu HSV + hình thái học + contour/Hough).
    """

    @abstractmethod
    def locate(self, img: np.ndarray) -> list[BBox]:
        """Nhận ảnh BGR và trả về danh sách các BBox nghi ngờ chứa biển báo."""
        raise NotImplementedError


class BaseClassifier(ABC):
    """
    Lớp cơ sở cho bộ phân loại biển báo.
    Các lớp con hiện tại: HogSvmClassifier, ResNet50Classifier, MobileNetV2Classifier.
    """

    @abstractmethod
    def predict(self, img: np.ndarray) -> Prediction:
        """Nhận ảnh đã qua tiền xử lý và trả về đối tượng Prediction."""
        raise NotImplementedError


# =============================================================================
# 3. CHỌN LOCALIZER VÀ CLASSIFIER BẰNG IF/ELIF TRỰC QUAN
# =============================================================================


def create_localizer(config: dict[str, Any], localizer_name: str | None = None) -> BaseLocalizer:
    """Khởi tạo bộ định vị biển báo theo cấu hình (dùng if/elif trực quan, dễ tra cứu)."""
    name = (localizer_name or config["pipeline"]["localizer"]).strip().lower()

    if name == "full_image":
        from src.localizers.full_image import FullImageLocalizer

        return FullImageLocalizer()
    elif name == "hsv_contour":
        from src.localizers.hsv_contour import HSVContourLocalizer

        return HSVContourLocalizer(config.get("localizers", {}).get("hsv_contour", {}))
    else:
        raise ValueError(
            f"Localizer '{name}' chưa được hỗ trợ. "
            "Các giá trị hiện có: 'full_image', 'hsv_contour'."
        )


def create_classifier(
    config: dict[str, Any],
    classes_map: dict[int, dict[str, Any]],
    classifier_name: str | None = None,
) -> BaseClassifier:
    """Khởi tạo mô hình phân loại theo cấu hình (dùng if/elif trực quan, dễ tra cứu)."""
    name = (classifier_name or config["pipeline"]["classifier"]).strip().lower()

    if name == "hog_svm":
        from src.classifiers.hog_svm import HogSvmClassifier

        return HogSvmClassifier(config=config, classes_map=classes_map)
    elif name == "resnet50":
        from src.classifiers.resnet50 import ResNet50Classifier

        return ResNet50Classifier(config=config, classes_map=classes_map)
    elif name == "mobilenetv2":
        from src.classifiers.mobilenetv2 import MobileNetV2Classifier

        return MobileNetV2Classifier(config=config, classes_map=classes_map)
    else:
        raise ValueError(
            f"Classifier '{name}' chưa được hỗ trợ. "
            "Các giá trị hợp lệ: 'hog_svm', 'resnet50', 'mobilenetv2'."
        )


# =============================================================================
# 4. PIPELINE CHÍNH — DÙNG CHUNG CHO ẢNH TĨNH, WEBCAM VÀ VIDEO SAU NÀY
# =============================================================================


class TrafficSignPipeline:
    """
    Pipeline nhận dạng biển báo giao thông thống nhất.
    Cả ảnh tĩnh (upload/webcam) và luồng video camera giả lập sau này đều gọi
    CHUNG một phương thức duy nhất: `process_frame(img)`.
    """

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        config_path: str | Path = "configs/config.yaml",
        localizer_name: str | None = None,
        classifier_name: str | None = None,
        localizer: BaseLocalizer | None = None,
        classifier: BaseClassifier | None = None,
        classes_map: dict[int, dict[str, Any]] | None = None,
    ) -> None:
        self.config = config if config is not None else load_config(config_path)
        self.classes_map = (
            classes_map
            if classes_map is not None
            else load_classes(self.config["paths"]["classes_file"])
        )

        self.localizer_name = (localizer_name or self.config["pipeline"]["localizer"]).strip().lower()
        self.classifier_name = (classifier_name or self.config["pipeline"]["classifier"]).strip().lower()
        self.confidence_threshold = float(self.config["pipeline"].get("confidence_threshold", 0.60))

        self.localizer: BaseLocalizer = (
            localizer if localizer is not None else create_localizer(self.config, self.localizer_name)
        )
        self.preprocessor = Preprocessor(
            config=self.config,
            model_type=self.classifier_name,
        )
        self.classifier: BaseClassifier = (
            classifier
            if classifier is not None
            else create_classifier(self.config, self.classes_map, self.classifier_name)
        )

    def process_frame(
        self,
        img: np.ndarray,
        return_intermediates: bool = True,
    ) -> PipelineResult:
        """
        Xử lý trọn vẹn một ảnh/khung hình BGR:
            img (BGR) -> Localizer -> Crop -> Preprocessor -> Classifier -> PipelineResult

        Tham số:
            img: Ảnh đầu vào định dạng BGR (NumPy uint8, shape H×W×3).
            return_intermediates: Có lưu ảnh trung gian từng bước tiền xử lý hay không
                (bật khi demo ảnh tĩnh; có thể tắt khi chạy video tốc độ cao).
        """
        if img is None or img.size == 0:
            raise ValueError("Ảnh đầu vào rỗng hoặc None.")
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"Ảnh đầu vào phải là ảnh màu 3 kênh BGR, nhận được shape={img.shape}.")

        t_start = time.perf_counter()

        # Bước 1: Định vị vùng chứa biển báo trên ảnh
        t0 = time.perf_counter()
        boxes = self.localizer.locate(img)
        localize_ms = (time.perf_counter() - t0) * 1000.0

        predictions: list[Prediction] = []
        intermediate_images: list[dict[str, np.ndarray]] = []
        preprocess_ms = 0.0
        classify_ms = 0.0

        # Bước 2 & 3: Với mỗi BBox -> cắt ảnh -> tiền xử lý -> phân loại
        for box in boxes:
            crop_bgr = box.crop(img)

            t_pre = time.perf_counter()
            processed_img, steps_dict = self.preprocessor.process(
                crop_bgr, return_steps=return_intermediates
            )
            preprocess_ms += (time.perf_counter() - t_pre) * 1000.0

            t_clf = time.perf_counter()
            pred = self.classifier.predict(processed_img)
            classify_ms += (time.perf_counter() - t_clf) * 1000.0

            # Đánh dấu cảnh báo nếu độ tin cậy thấp hơn ngưỡng trong config.yaml
            pred.is_uncertain = pred.confidence < self.confidence_threshold

            predictions.append(pred)
            intermediate_images.append(steps_dict if return_intermediates else {})

        total_ms = (time.perf_counter() - t_start) * 1000.0
        timings_ms = {
            "localize_ms": round(localize_ms, 2),
            "preprocess_ms": round(preprocess_ms, 2),
            "classify_ms": round(classify_ms, 2),
            "total_ms": round(total_ms, 2),
        }

        return PipelineResult(
            boxes=boxes,
            predictions=predictions,
            intermediate_images=intermediate_images,
            timings_ms=timings_ms,
        )
