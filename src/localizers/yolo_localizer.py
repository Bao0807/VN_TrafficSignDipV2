"""
Bộ định vị biển báo giao thông đường phố dùng mô hình học sâu `YOLOv8n` 1 lớp (`traffic_sign`),
kế thừa `BaseLocalizer` trong `src/pipeline.py`.

Thiết kế tối ưu cho Windows CPU (không cần cài PyTorch ~2,5 GB trên máy chạy demo):
  - Huấn luyện `YOLOv8n` 1 lớp trên Google Colab T4 GPU (`notebooks/07_train_yolo_localizer.ipynb`)
    rồi xuất tệp nhẹ `weights/yolo_sign_localizer.onnx` (~12 MB, opset 12).
  - Chạy suy luận trực tiếp bằng `cv2.dnn.readNetFromONNX` có sẵn trong OpenCV (hoặc `onnxruntime`
    nếu đã cài, hoặc `.pt` qua `ultralytics` nếu dùng trọng số PyTorch).
  - Quy trình 4 bước rõ ràng:
      1. Letterbox resize ảnh đường phố về `640×640` (giữ nguyên tỷ lệ, đệm xám 114).
      2. Forward qua mạng ONNX thu tensor đầu ra YOLOv8 `(1, 5, 8400)`.
      3. Lọc theo ngưỡng `conf_threshold`, quy đổi ngược về tọa độ ảnh gốc & nới biên `+12%`
         để khớp chính xác dữ liệu huấn luyện của 3 mô hình phân loại (M1, M2, M3).
      4. Khử trùng lặp bằng Non-Maximum Suppression (NMS theo IoU).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.localizers.geometry import nms_boxes
from src.pipeline import BaseLocalizer, BBox
from src.utils import resolve_path


def letterbox_image(
    img_bgr: np.ndarray,
    new_shape: int = 640,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, float, float]:
    """
    Co giãn ảnh giữ đúng tỷ lệ gốc và đệm viền vuông `new_shape × new_shape` chuẩn YOLOv8.
    Trả về `(padded_bgr, scale_ratio, pad_left, pad_top)`.
    """
    orig_h, orig_w = img_bgr.shape[:2]
    ratio = min(float(new_shape) / max(orig_h, 1), float(new_shape) / max(orig_w, 1))
    new_w = max(1, int(round(orig_w * ratio)))
    new_h = max(1, int(round(orig_h * ratio)))

    if (orig_w, orig_h) != (new_w, new_h):
        interp = cv2.INTER_AREA if ratio < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=interp)
    else:
        resized = img_bgr

    dw = (new_shape - new_w) / 2.0
    dh = (new_shape - new_h) / 2.0
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))

    # Đảm bảo kích thước đầu ra chính xác tuyệt đối bằng new_shape × new_shape
    if left + right + new_w != new_shape:
        right = new_shape - new_w - left
    if top + bottom + new_h != new_shape:
        bottom = new_shape - new_h - top

    padded = cv2.copyMakeBorder(
        resized,
        top=max(0, top),
        bottom=max(0, bottom),
        left=max(0, left),
        right=max(0, right),
        borderType=cv2.BORDER_CONSTANT,
        value=color,
    )
    return padded, ratio, float(left), float(top)


def decode_yolov8_output(
    raw_output: np.ndarray,
    orig_w: int,
    orig_h: int,
    ratio: float,
    pad_left: float,
    pad_top: float,
    imgsz: int = 640,
    conf_threshold: float = 0.35,
    nms_iou_threshold: float = 0.45,
    min_box_side: int = 12,
    padding_ratio: float = 0.12,
    max_boxes: int = 15,
) -> list[BBox]:
    """
    Giải mã tensor đầu ra chuẩn YOLOv8 `(1, 4+C, N)` thành danh sách `BBox` trên ảnh gốc.
    Hoạt động tối ưu cho 1 lớp (`C=1`, shape `(1, 5, 8400)`) lẫn đa lớp (`C>1`).
    """
    arr = np.asarray(raw_output, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Đầu ra YOLO không hợp lệ, nhận được shape={raw_output.shape}")

    # YOLOv8 xuất dạng (4+C, 8400) -> chuyển vị sang (8400, 4+C)
    if arr.shape[0] < arr.shape[1] and arr.shape[0] >= 5:
        preds = arr.T
    else:
        preds = arr

    if preds.shape[1] < 5:
        return []

    scores = np.max(preds[:, 4:], axis=1)
    keep_mask = scores >= float(conf_threshold)
    if not np.any(keep_mask):
        return []

    filtered_boxes = preds[keep_mask, :4]
    filtered_scores = scores[keep_mask]

    # Nếu tọa độ bị chuẩn hóa [0, 1] thì quy đổi về pixel của ảnh letterbox imgsz
    if float(np.max(filtered_boxes)) <= 1.5:
        filtered_boxes = filtered_boxes * float(imgsz)

    cx = filtered_boxes[:, 0]
    cy = filtered_boxes[:, 1]
    bw = filtered_boxes[:, 2]
    bh = filtered_boxes[:, 3]

    # Chuyển từ (cx, cy, w, h) trên letterbox về tọa độ (x1, y1, x2, y2) trên ảnh gốc
    x1_orig = (cx - bw * 0.5 - pad_left) / max(ratio, 1e-6)
    y1_orig = (cy - bh * 0.5 - pad_top) / max(ratio, 1e-6)
    x2_orig = (cx + bw * 0.5 - pad_left) / max(ratio, 1e-6)
    y2_orig = (cy + bh * 0.5 - pad_top) / max(ratio, 1e-6)

    candidates: list[BBox] = []
    for i in range(len(filtered_scores)):
        ox1 = max(0.0, min(float(orig_w), float(x1_orig[i])))
        oy1 = max(0.0, min(float(orig_h), float(y1_orig[i])))
        ox2 = max(0.0, min(float(orig_w), float(x2_orig[i])))
        oy2 = max(0.0, min(float(orig_h), float(y2_orig[i])))

        box_w = ox2 - ox1
        box_h = oy2 - oy1
        if box_w < float(min_box_side) or box_h < float(min_box_side):
            continue

        # Nới rộng biên +12% khớp hệt quy trình cắt dữ liệu huấn luyện M1/M2/M3
        px_pad = box_w * float(padding_ratio)
        py_pad = box_h * float(padding_ratio)
        px1 = max(0, int(round(ox1 - px_pad)))
        py1 = max(0, int(round(oy1 - py_pad)))
        px2 = min(orig_w, int(round(ox2 + px_pad)))
        py2 = min(orig_h, int(round(oy2 + py_pad)))

        if px2 <= px1 or py2 <= py1:
            continue

        candidates.append(
            BBox(
                x1=px1,
                y1=py1,
                x2=px2,
                y2=py2,
                score=round(float(filtered_scores[i]), 4),
            )
        )

    return nms_boxes(
        candidates=candidates,
        iou_threshold=float(nms_iou_threshold),
        max_boxes=int(max_boxes),
    )


class YoloLocalizer(BaseLocalizer):
    """Định vị nhiều biển báo trên ảnh đường phố & Camera bằng YOLOv8n 1 lớp (`traffic_sign`)."""

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        weights_path: str | Path | None = None,
        _custom_forward: Any | None = None,
    ) -> None:
        cfg = params or {}
        raw_wpath = weights_path if weights_path is not None else cfg.get("weights_path", "weights/yolo_sign_localizer.onnx")
        self.weights_path = resolve_path(raw_wpath)
        self.imgsz = int(cfg.get("imgsz", 640))
        self.conf_threshold = float(cfg.get("conf_threshold", 0.35))
        self.nms_iou_threshold = float(cfg.get("nms_iou_threshold", 0.45))
        self.min_box_side = int(cfg.get("min_box_side", 12))
        self.padding_ratio = float(cfg.get("padding_ratio", 0.12))
        self.max_boxes = int(cfg.get("max_boxes", 15))

        self.backend: str = "custom"
        self._net: Any = None
        self._ort_session: Any = None
        self._ort_input_name: str = ""
        self._ultra_model: Any = None
        self._custom_forward = _custom_forward

        if _custom_forward is not None:
            return

        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"Chưa có tệp trọng số bộ định vị YOLO: {self.weights_path}. "
                "Hãy chạy notebook `notebooks/07_train_yolo_localizer.ipynb` trên Google Colab (T4 GPU ~5-8 phút) "
                "và chép tệp `yolo_sign_localizer.onnx` về thư mục `weights/`."
            )

        suffix = self.weights_path.suffix.lower()
        if suffix == ".onnx":
            self._init_onnx_backend()
        elif suffix == ".pt":
            self._init_ultralytics_backend()
        else:
            raise ValueError(f"Định dạng trọng số YOLO không hỗ trợ: {self.weights_path.name} (dùng .onnx hoặc .pt)")

    def _init_onnx_backend(self) -> None:
        """Ưu tiên `onnxruntime` nếu có cài; mặc định chạy thẳng bằng `cv2.dnn` có sẵn trong OpenCV."""
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]

            self._ort_session = ort.InferenceSession(
                str(self.weights_path), providers=["CPUExecutionProvider"]
            )
            self._ort_input_name = self._ort_session.get_inputs()[0].name
            self.backend = "onnxruntime"
            # Warm-up 1 lượt
            dummy = np.zeros((1, 3, self.imgsz, self.imgsz), dtype=np.float32)
            self._ort_session.run(None, {self._ort_input_name: dummy})
            return
        except ImportError:
            pass

        self._net = cv2.dnn.readNetFromONNX(str(self.weights_path))
        self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.backend = "opencv_dnn"
        # Warm-up 1 lượt để ổn định độ trễ ngay ở khung hình đầu tiên
        dummy = np.zeros((1, 3, self.imgsz, self.imgsz), dtype=np.float32)
        self._net.setInput(dummy)
        self._net.forward()

    def _init_ultralytics_backend(self) -> None:
        try:
            from ultralytics import YOLO  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Tệp `.pt` cần cài gói `ultralytics`. Khuyên dùng tệp `yolo_sign_localizer.onnx` "
                "để chạy nhẹ trực tiếp bằng OpenCV DNN mà không cần cài PyTorch."
            ) from exc
        self._ultra_model = YOLO(str(self.weights_path))
        self.backend = "ultralytics"

    def _run_onnx_forward(self, blob: np.ndarray) -> np.ndarray:
        if self._custom_forward is not None:
            return self._custom_forward(blob)
        if self.backend == "onnxruntime":
            outputs = self._ort_session.run(None, {self._ort_input_name: blob})
            return np.asarray(outputs[0], dtype=np.float32)
        self._net.setInput(blob)
        return np.asarray(self._net.forward(), dtype=np.float32)

    def locate(self, img: np.ndarray) -> list[BBox]:
        """Phát hiện danh sách `BBox` chứa biển báo trên ảnh toàn cảnh đường phố (BGR)."""
        orig_h, orig_w = img.shape[:2]

        if self.backend == "ultralytics":
            results = self._ultra_model.predict(
                source=img,
                imgsz=self.imgsz,
                conf=self.conf_threshold,
                iou=self.nms_iou_threshold,
                verbose=False,
            )
            candidates: list[BBox] = []
            if results and len(results) > 0 and results[0].boxes is not None:
                xyxy = results[0].boxes.xyxy.cpu().numpy()
                confs = results[0].boxes.conf.cpu().numpy()
                for (ox1, oy1, ox2, oy2), sc in zip(xyxy, confs):
                    bw, bh = float(ox2 - ox1), float(oy2 - oy1)
                    if bw < self.min_box_side or bh < self.min_box_side:
                        continue
                    px_pad = bw * self.padding_ratio
                    py_pad = bh * self.padding_ratio
                    px1 = max(0, int(round(ox1 - px_pad)))
                    py1 = max(0, int(round(oy1 - py_pad)))
                    px2 = min(orig_w, int(round(ox2 + px_pad)))
                    py2 = min(orig_h, int(round(oy2 + py_pad)))
                    if px2 > px1 and py2 > py1:
                        candidates.append(BBox(x1=px1, y1=py1, x2=px2, y2=py2, score=round(float(sc), 4)))
            return nms_boxes(candidates, iou_threshold=self.nms_iou_threshold, max_boxes=self.max_boxes)

        # Quy trình chuẩn ONNX (OpenCV DNN / ONNX Runtime): Letterbox -> Blob NCHW RGB [0,1] -> Forward -> Decode + NMS
        padded_bgr, ratio, pad_left, pad_top = letterbox_image(img, new_shape=self.imgsz)
        blob = cv2.dnn.blobFromImage(
            padded_bgr,
            scalefactor=1.0 / 255.0,
            size=(self.imgsz, self.imgsz),
            mean=(0.0, 0.0, 0.0),
            swapRB=True,
            crop=False,
        )
        raw_output = self._run_onnx_forward(blob)
        return decode_yolov8_output(
            raw_output=raw_output,
            orig_w=orig_w,
            orig_h=orig_h,
            ratio=ratio,
            pad_left=pad_left,
            pad_top=pad_top,
            imgsz=self.imgsz,
            conf_threshold=self.conf_threshold,
            nms_iou_threshold=self.nms_iou_threshold,
            min_box_side=self.min_box_side,
            padding_ratio=self.padding_ratio,
            max_boxes=self.max_boxes,
        )
