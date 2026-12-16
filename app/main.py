"""
Backend API FastAPI cho ứng dụng Web App Nhận dạng Biển báo Giao thông Việt Nam (VN-Sign AI).

Kiến trúc tách bạch chuẩn thực tế (Production):
    Frontend (HTML/CSS/JS tại app/static/)
        <--> REST API & MJPEG Stream (FastAPI tại app/main.py)
        <--> Đầu mối duy nhất `TrafficSignPipeline.process_frame()` (src/pipeline.py)
             & Động cơ Camera + Tracking (`src/camera.py`, dùng `YoloLocalizer` YOLOv8n 1 lớp)

Khởi chạy trên Windows CPU (OFFLINE):
    uvicorn app.main:app --host 127.0.0.1 --port 8000
    (Truy cập Web App tại http://127.0.0.1:8000 | Tài liệu API Swagger tại http://127.0.0.1:8000/docs)
"""

from __future__ import annotations

import base64
from collections import OrderedDict
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Iterator
import uuid

# Tắt oneDNN trước khi nạp TensorFlow để tránh tranh chấp luồng trên CPU Intel Hybrid Windows
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.camera import (
    CameraFrameProcessor,
    TemporalTracker,
    build_test_simulation_catalog,
)
from src.pipeline import (
    BaseClassifier,
    BaseLocalizer,
    TrafficSignPipeline,
    create_classifier,
    create_localizer,
)
from src.utils import load_classes, load_config, read_image_bgr, resolve_path

# =============================================================================
# CẤU HÌNH & BỘ ĐỆM MÔ HÌNH / LOCALIZER / PHIÊN CAMERA TRONG RAM
# =============================================================================

BASE_CONFIG = load_config("configs/config.yaml")
CLASSES_MAP = load_classes(BASE_CONFIG["paths"]["classes_file"])
STATIC_DIR = Path(__file__).resolve().parent / "static"
SAMPLES_DIR = resolve_path(BASE_CONFIG["paths"].get("sample_images_dir", "data/samples"))
FIGURES_DIR = resolve_path(BASE_CONFIG["paths"]["figures_dir"])
TABLES_DIR = resolve_path(BASE_CONFIG["paths"]["tables_dir"])
TMP_VIDEO_DIR = Path(tempfile.gettempdir()) / "vnsign_camera_videos"
TMP_VIDEO_DIR.mkdir(parents=True, exist_ok=True)

MODEL_META: dict[str, dict[str, str]] = {
    "mobilenetv2": {
        "code": "M3",
        "name": "MobileNetV2",
        "tag": "Nhẹ • 65.9 FPS",
    },
    "resnet50": {
        "code": "M2",
        "name": "ResNet50",
        "tag": "Bền vững cao",
    },
    "hog_svm": {
        "code": "M1",
        "name": "HOG + SVM",
        "tag": "Truyền thống • 145 FPS",
    },
}

_CLASSIFIER_CACHE: dict[str, BaseClassifier] = {}
_LOCALIZER_CACHE: dict[str, BaseLocalizer] = {}
_SIM_CATALOG_CACHE: list[dict[str, Any]] | None = None
_SESSION_TRACKERS: OrderedDict[str, TemporalTracker] = OrderedDict()
_VIDEO_JOBS: OrderedDict[str, dict[str, Any]] = OrderedDict()

MAX_SESSION_TRACKERS = 16
MAX_VIDEO_JOBS = 6
MAX_VIDEO_BYTES = 80 * 1024 * 1024  # Giới hạn 80 MB cho video tải lên


def _get_classifier(model_key: str) -> BaseClassifier:
    """Nạp và giữ mô hình phân loại trong RAM để mọi lượt gọi sau phản hồi tức thì."""
    key = model_key.strip().lower()
    if key not in MODEL_META:
        raise HTTPException(status_code=400, detail=f"Mô hình không hợp lệ: {model_key}")
    if key not in _CLASSIFIER_CACHE:
        w_path = resolve_path(BASE_CONFIG["models"][key]["weights_path"])
        if not w_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Chưa có tệp trọng số cho {MODEL_META[key]['name']}: {w_path.name}",
            )
        _CLASSIFIER_CACHE[key] = create_classifier(BASE_CONFIG, CLASSES_MAP, classifier_name=key)
    return _CLASSIFIER_CACHE[key]


def _get_localizer(loc_key: str) -> BaseLocalizer:
    """Nạp và giữ bộ định vị (`full_image` hoặc `yolo`) trong RAM để suy luận nhanh trên CPU."""
    key = loc_key.strip().lower()
    if key not in ("full_image", "yolo"):
        raise HTTPException(status_code=400, detail=f"Bộ định vị không hợp lệ: {loc_key}")
    if key not in _LOCALIZER_CACHE:
        if key == "yolo":
            w_path = resolve_path(
                BASE_CONFIG.get("localizers", {}).get("yolo", {}).get("weights_path", "weights/yolo_sign_localizer.onnx")
            )
            if not w_path.exists():
                raise HTTPException(
                    status_code=404,
                    detail=(
                        f"Chưa có tệp trọng số định vị YOLO ({w_path.name}). "
                        "Hãy chạy `notebooks/07_train_yolo_localizer.ipynb` trên Google Colab (T4 GPU ~5-8 phút) "
                        "và đặt tệp `yolo_sign_localizer.onnx` vào thư mục `weights/`."
                    ),
                )
        _LOCALIZER_CACHE[key] = create_localizer(BASE_CONFIG, localizer_name=key)
    return _LOCALIZER_CACHE[key]


def _get_sim_catalog() -> list[dict[str, Any]]:
    """Nạp 1 lần danh sách khung hình đường phố thực tế từ tập TEST gốc (`data/raw/`)."""
    global _SIM_CATALOG_CACHE
    if _SIM_CATALOG_CACHE is None:
        _SIM_CATALOG_CACHE = build_test_simulation_catalog(BASE_CONFIG, max_frames=40)
    return _SIM_CATALOG_CACHE


def _get_session_tracker(session_id: str, reset: bool = False) -> TemporalTracker:
    """Quản lý `TemporalTracker` theo phiên camera (LRU tối đa 16 phiên)."""
    sid = (session_id or "default").strip()[:64]
    cam_cfg = BASE_CONFIG.get("camera", {})
    if sid not in _SESSION_TRACKERS:
        if len(_SESSION_TRACKERS) >= MAX_SESSION_TRACKERS:
            _SESSION_TRACKERS.popitem(last=False)
        _SESSION_TRACKERS[sid] = TemporalTracker(
            min_hits=int(cam_cfg.get("tracker_min_hits", 2)),
            iou_threshold=float(cam_cfg.get("tracker_iou_threshold", 0.30)),
            max_age=int(cam_cfg.get("tracker_max_age", 3)),
        )
    else:
        _SESSION_TRACKERS.move_to_end(sid)

    tracker = _SESSION_TRACKERS[sid]
    if reset:
        tracker.reset()
    return tracker


def _encode_bgr_data_uri(img_bgr: np.ndarray, max_dim: int = 320, as_jpeg: bool = False, quality: int = 86) -> str:
    """Mã hóa ảnh BGR thành chuỗi base64 PNG/JPEG gọn nhẹ để hiển thị trực tiếp trên trình duyệt."""
    h, w = img_bgr.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        img_bgr = cv2.resize(
            img_bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA
        )
    if as_jpeg:
        ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        mime = "image/jpeg"
    else:
        ok, buf = cv2.imencode(".png", img_bgr)
        mime = "image/png"
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _build_pipeline(
    model_key: str,
    denoise: bool,
    clahe: bool,
    confidence_threshold: float,
    localizer_name: str = "full_image",
) -> TrafficSignPipeline:
    """Tạo Pipeline nhẹ dùng lại Localizer & Classifier đã cache trong RAM."""
    cfg = deepcopy(BASE_CONFIG)
    cfg["preprocessing"]["denoise"]["enabled"] = bool(denoise)
    cfg["preprocessing"]["contrast"]["enabled"] = bool(clahe)
    cfg["pipeline"]["confidence_threshold"] = float(confidence_threshold)

    loc = _get_localizer(localizer_name)
    clf = _get_classifier(model_key)
    return TrafficSignPipeline(
        config=cfg,
        localizer_name=localizer_name,
        localizer=loc,
        classifier_name=model_key,
        classifier=clf,
        classes_map=CLASSES_MAP,
    )


def _serialize_camera_detections(detections: list[Any]) -> list[dict[str, Any]]:
    """Đóng gói danh sách biển báo đã phát hiện thành JSON gọn cho Frontend."""
    out: list[dict[str, Any]] = []
    for item in detections:
        pred = item.prediction
        bbox = item.bbox
        cls_meta = CLASSES_MAP.get(pred.label_id, {})
        out.append(
            {
                "track_id": int(item.track_id),
                "bbox": {
                    "x1": int(bbox.x1),
                    "y1": int(bbox.y1),
                    "x2": int(bbox.x2),
                    "y2": int(bbox.y2),
                    "width": int(bbox.width),
                    "height": int(bbox.height),
                    "score": round(float(bbox.score), 3),
                },
                "crop_image": _encode_bgr_data_uri(item.crop_bgr, max_dim=120, as_jpeg=True, quality=88),
                "prediction": {
                    "label_id": int(pred.label_id),
                    "label_name": pred.label_name,
                    "group_name": pred.group_name,
                    "qcvn_code": str(cls_meta.get("qcvn_code", "")),
                    "confidence": round(float(pred.confidence), 4),
                    "confidence_pct": round(float(pred.confidence) * 100.0, 2),
                    "is_uncertain": bool(pred.is_uncertain),
                    "top_k": pred.top_k,
                },
            }
        )
    return out


async def _load_input_image(
    file: UploadFile | None,
    sample_filename: str | None,
    street_sim_index: int | None = None,
) -> tuple[np.ndarray, dict[str, Any] | None, list[dict[str, Any]] | None]:
    """Đọc ảnh BGR từ tệp upload, bộ 52 ảnh biển đã cắt, HOẶC ảnh đường phố tập Test."""
    if file is not None and file.filename:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Tệp ảnh tải lên rỗng.")
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise HTTPException(status_code=400, detail="Không thể giải mã tệp ảnh (chỉ hỗ trợ JPG/PNG/WEBP/BMP).")
        return img_bgr, None, None

    if street_sim_index is not None:
        catalog = _get_sim_catalog()
        if street_sim_index < 0 or street_sim_index >= len(catalog):
            raise HTTPException(status_code=404, detail=f"Không tìm thấy ảnh đường phố mẫu #{street_sim_index}")
        entry = catalog[street_sim_index]
        img_bgr = read_image_bgr(Path(entry["img_path"]))
        return img_bgr, {"filename": entry["filename"], "num_gt": entry["num_gt"]}, entry["gt_boxes"]

    if sample_filename:
        safe_name = Path(sample_filename).name
        sample_path = SAMPLES_DIR / safe_name
        if not sample_path.exists():
            raise HTTPException(status_code=404, detail=f"Không tìm thấy ảnh mẫu: {safe_name}")
        img_bgr = read_image_bgr(sample_path)
        gt_info = None
        manifest_file = SAMPLES_DIR / "samples_manifest.json"
        if manifest_file.exists():
            for item in json.loads(manifest_file.read_text(encoding="utf-8")):
                if item.get("filename") == safe_name:
                    gt_info = item
                    break
        return img_bgr, gt_info, None

    raise HTTPException(status_code=400, detail="Vui lòng tải ảnh lên hoặc chọn một ảnh mẫu.")


def _run_single_model_inference(
    img_bgr: np.ndarray,
    model_key: str,
    denoise: bool,
    clahe: bool,
    confidence_threshold: float,
    include_steps: bool = True,
    include_gradcam: bool = True,
) -> dict[str, Any]:
    """Chạy `TrafficSignPipeline.process_frame()` ở chế độ biển đã cắt (`full_image`)."""
    pipe = _build_pipeline(model_key, denoise, clahe, confidence_threshold, localizer_name="full_image")
    result = pipe.process_frame(img_bgr, return_intermediates=True)
    pred = result.predictions[0]
    steps = result.intermediate_images[0]

    step_payload: list[dict[str, Any]] = []
    if include_steps:
        step_labels = [
            ("original", "Ảnh gốc"),
            ("denoised", "Khử nhiễu"),
            ("enhanced", "CLAHE"),
            ("resized", "Resize"),
            ("normalized", "Chuẩn hóa"),
        ]
        for k, title in step_labels:
            im = steps[k]
            step_payload.append(
                {
                    "key": k,
                    "label": title,
                    "width": int(im.shape[1]),
                    "height": int(im.shape[0]),
                    "image": _encode_bgr_data_uri(im, max_dim=240),
                }
            )

    gradcam_payload: dict[str, Any] | None = None
    if include_gradcam and model_key in ("resnet50", "mobilenetv2"):
        from src.evaluation.gradcam import compute_gradcam_heatmap, overlay_gradcam_on_image

        x_norm, _ = pipe.preprocessor.process(img_bgr, return_steps=False)
        keras_model, layer_name = pipe.classifier.get_gradcam_model_and_layer()
        heatmap = compute_gradcam_heatmap(keras_model, x_norm, layer_name, class_index=pred.label_id)
        overlay_bgr = overlay_gradcam_on_image(steps["resized"], heatmap, alpha=0.45)
        gradcam_payload = {
            "layer_name": layer_name,
            "input_image": _encode_bgr_data_uri(steps["resized"], max_dim=260),
            "overlay_image": _encode_bgr_data_uri(overlay_bgr, max_dim=260),
        }

    cls_meta = CLASSES_MAP.get(pred.label_id, {})
    return {
        "mode": "full_image",
        "model_key": model_key,
        "model_code": MODEL_META[model_key]["code"],
        "model_name": MODEL_META[model_key]["name"],
        "prediction": {
            "label_id": pred.label_id,
            "label_name": pred.label_name,
            "group_name": pred.group_name,
            "qcvn_code": str(cls_meta.get("qcvn_code", "")),
            "confidence": round(float(pred.confidence), 4),
            "confidence_pct": round(float(pred.confidence) * 100.0, 2),
            "is_uncertain": bool(pred.is_uncertain),
            "threshold": float(confidence_threshold),
            "top_k": pred.top_k,
        },
        "timings_ms": result.timings_ms,
        "fps": round(1000.0 / max(result.timings_ms["total_ms"], 1e-3), 1),
        "steps": step_payload,
        "gradcam": gradcam_payload,
    }


def _run_street_scene_inference(
    img_bgr: np.ndarray,
    model_key: str,
    denoise: bool,
    clahe: bool,
    confidence_threshold: float,
    gt_boxes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Chạy `YoloLocalizer` (YOLOv8n 1 lớp) + Classifier trên ảnh toàn cảnh đường phố."""
    cfg = deepcopy(BASE_CONFIG)
    cfg["preprocessing"]["denoise"]["enabled"] = bool(denoise)
    cfg["preprocessing"]["contrast"]["enabled"] = bool(clahe)
    loc = _get_localizer("yolo")
    clf = _get_classifier(model_key)

    proc = CameraFrameProcessor(
        config=cfg,
        classes_map=CLASSES_MAP,
        localizer_name="yolo",
        localizer=loc,
        classifier_name=model_key,
        classifier=clf,
        confidence_threshold=confidence_threshold,
    )
    cam_res = proc.process_bgr(
        frame_bgr=img_bgr,
        use_tracker=False,
        draw_hud=False,
        gt_boxes=None,
    )

    return {
        "mode": "yolo",
        "model_key": model_key,
        "model_code": MODEL_META[model_key]["code"],
        "model_name": MODEL_META[model_key]["name"],
        "threshold": float(confidence_threshold),
        "raw_boxes_count": int(cam_res.raw_boxes_count),
        "timings_ms": cam_res.timings_ms,
        "fps": cam_res.fps,
        "annotated_image": _encode_bgr_data_uri(cam_res.annotated_bgr, max_dim=1200, as_jpeg=True, quality=88),
        "detections": _serialize_camera_detections(cam_res.detections),
        "num_gt_boxes": len(gt_boxes) if gt_boxes else None,
    }


# =============================================================================
# KHỞI TẠO FASTAPI APP & ĐĂNG KÝ ROUTER + TÀI NGUYÊN TĨNH
# =============================================================================

app = FastAPI(
    title="VN-Sign AI — Nhận dạng Biển báo Giao thông Việt Nam",
    description="REST API & Camera giả lập (YOLOv8n + M1/M2/M3) nhận dạng 52 loại biển báo QCVN 41:2019/BGTVT.",
    version="2.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if SAMPLES_DIR.exists():
    app.mount("/media/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")
if FIGURES_DIR.exists():
    app.mount("/media/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")


@app.get("/", include_in_schema=False)
def serve_home() -> FileResponse:
    """Trả về giao diện Web App chính."""
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    """Kiểm tra trạng thái hệ thống, danh sách trọng số phân loại và bộ định vị YOLO."""
    models_status = []
    for key, meta in MODEL_META.items():
        w_path = resolve_path(BASE_CONFIG["models"][key]["weights_path"])
        ready = w_path.exists()
        size_mb = round(w_path.stat().st_size / (1024 * 1024), 2) if ready else 0.0
        models_status.append(
            {
                "key": key,
                "code": meta["code"],
                "name": meta["name"],
                "tag": meta["tag"],
                "ready": ready,
                "size_mb": size_mb,
            }
        )

    yolo_w = resolve_path(
        BASE_CONFIG.get("localizers", {}).get("yolo", {}).get("weights_path", "weights/yolo_sign_localizer.onnx")
    )
    yolo_ready = yolo_w.exists()
    yolo_size_mb = round(yolo_w.stat().st_size / (1024 * 1024), 2) if yolo_ready else 0.0
    cam_cfg = BASE_CONFIG.get("camera", {})

    return {
        "status": "ok",
        "num_classes": len(CLASSES_MAP),
        "default_model": BASE_CONFIG["pipeline"]["classifier"],
        "default_threshold": float(BASE_CONFIG["pipeline"]["confidence_threshold"]),
        "camera_default_threshold": float(cam_cfg.get("confidence_threshold", 0.65)),
        "default_denoise": bool(BASE_CONFIG["preprocessing"]["denoise"]["enabled"]),
        "default_clahe": bool(BASE_CONFIG["preprocessing"]["contrast"]["enabled"]),
        "localizers": ["full_image", "yolo"],
        "yolo_ready": yolo_ready,
        "yolo_size_mb": yolo_size_mb,
        "yolo_weights_name": yolo_w.name,
        "models": models_status,
    }


@app.get("/api/samples")
def api_samples() -> dict[str, Any]:
    """Trả về danh sách đủ 52 ảnh biển báo đã cắt offline từ tập Test để thử nhanh 1-click."""
    manifest_file = SAMPLES_DIR / "samples_manifest.json"
    if not manifest_file.exists():
        return {"samples": []}
    raw = json.loads(manifest_file.read_text(encoding="utf-8"))
    items = []
    for item in raw:
        fname = item["filename"]
        if (SAMPLES_DIR / fname).exists():
            items.append({**item, "url": f"/media/samples/{fname}"})
    return {"samples": items}


@app.post("/api/predict")
async def api_predict(
    file: UploadFile | None = File(default=None),
    sample_filename: str | None = Form(default=None),
    street_sim_index: int | None = Form(default=None),
    localizer: str = Form(default="full_image"),
    model: str = Form(default="mobilenetv2"),
    denoise: bool = Form(default=True),
    clahe: bool = Form(default=True),
    confidence_threshold: float = Form(default=0.60),
    include_gradcam: bool = Form(default=True),
) -> dict[str, Any]:
    """
    Nhận dạng biển báo theo 2 chế độ:
      - `localizer="full_image"`: ảnh biển báo đã cắt sẵn (hiển thị 5 bước tiền xử lý + Grad-CAM).
      - `localizer="yolo"`: ảnh đường phố toàn cảnh (tự định vị nhiều biển bằng YOLOv8n 1 lớp).
    """
    loc_key = localizer.strip().lower()
    if loc_key not in ("full_image", "yolo"):
        raise HTTPException(status_code=400, detail=f"Bộ định vị không hợp lệ: {localizer}")

    img_bgr, gt_info, gt_boxes = await _load_input_image(file, sample_filename, street_sim_index)
    if loc_key == "yolo":
        payload = _run_street_scene_inference(
            img_bgr=img_bgr,
            model_key=model,
            denoise=denoise,
            clahe=clahe,
            confidence_threshold=confidence_threshold,
            gt_boxes=gt_boxes,
        )
    else:
        payload = _run_single_model_inference(
            img_bgr=img_bgr,
            model_key=model,
            denoise=denoise,
            clahe=clahe,
            confidence_threshold=confidence_threshold,
            include_steps=True,
            include_gradcam=include_gradcam,
        )
    payload["ground_truth"] = gt_info
    payload["image_size"] = [int(img_bgr.shape[1]), int(img_bgr.shape[0])]
    return payload


@app.post("/api/compare")
async def api_compare(
    file: UploadFile | None = File(default=None),
    sample_filename: str | None = Form(default=None),
    denoise: bool = Form(default=True),
    clahe: bool = Form(default=True),
    confidence_threshold: float = Form(default=0.60),
) -> dict[str, Any]:
    """Chạy song song cùng 1 ảnh qua tất cả các mô hình có sẵn (M1, M2, M3)."""
    img_bgr, gt_info, _ = await _load_input_image(file, sample_filename)
    results: list[dict[str, Any]] = []
    for m_key in ("hog_svm", "resnet50", "mobilenetv2"):
        w_path = resolve_path(BASE_CONFIG["models"][m_key]["weights_path"])
        if not w_path.exists():
            continue
        res = _run_single_model_inference(
            img_bgr=img_bgr,
            model_key=m_key,
            denoise=denoise,
            clahe=clahe,
            confidence_threshold=confidence_threshold,
            include_steps=False,
            include_gradcam=True,
        )
        results.append(res)

    return {
        "input_preview": _encode_bgr_data_uri(img_bgr, max_dim=260),
        "image_size": [int(img_bgr.shape[1]), int(img_bgr.shape[0])],
        "ground_truth": gt_info,
        "results": results,
    }


# =============================================================================
# CAMERA GIẢ LẬP: (1) ĐƯỜNG PHỐ TẬP TEST, (2) VIDEO UPLOAD, (3) WEBCAM LIVE
# =============================================================================


@app.get("/api/camera/sim-frames")
def api_camera_sim_frames() -> dict[str, Any]:
    """Trả về chuỗi khung hình đường phố thực tế từ tập TEST gốc để giả lập hành trình 1-click."""
    catalog = _get_sim_catalog()
    frames = [
        {
            "index": idx,
            "filename": item["filename"],
            "width": item["width"],
            "height": item["height"],
            "num_gt": item["num_gt"],
            "num_clear": item["num_clear"],
            "thumb_url": f"/api/camera/sim-thumb/{idx}",
        }
        for idx, item in enumerate(catalog)
    ]
    return {"total": len(frames), "frames": frames}


@app.get("/api/camera/sim-thumb/{idx}", include_in_schema=False)
def api_camera_sim_thumb(idx: int) -> Response:
    """Ảnh thu nhỏ JPEG nhẹ cho bộ chọn ảnh đường phố mẫu."""
    catalog = _get_sim_catalog()
    if idx < 0 or idx >= len(catalog):
        raise HTTPException(status_code=404, detail="Không tìm thấy khung hình mẫu.")
    img = read_image_bgr(Path(catalog[idx]["img_path"]))
    h, w = img.shape[:2]
    scale = min(1.0, 220.0 / max(w, 1))
    thumb = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        raise HTTPException(status_code=500, detail="Không tạo được ảnh thu nhỏ.")
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@app.post("/api/camera/frame")
async def api_camera_frame(
    file: UploadFile | None = File(default=None),
    sim_index: int | None = Form(default=None),
    model: str = Form(default="mobilenetv2"),
    confidence_threshold: float = Form(default=0.65),
    use_tracker: bool = Form(default=True),
    show_gt: bool = Form(default=False),
    session_id: str = Form(default="default"),
    reset_tracker: bool = Form(default=False),
) -> dict[str, Any]:
    """
    Xử lý 1 khung hình Camera giả lập (từ Webcam trực tiếp HOẶC chuỗi ảnh đường phố tập Test),
    dùng `YoloLocalizer` + `TemporalTracker` theo `session_id`.
    """
    frame_meta: dict[str, Any] = {}
    gt_boxes: list[dict[str, Any]] | None = None

    if file is not None and file.filename:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Khung hình tải lên rỗng.")
        img_bgr = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise HTTPException(status_code=400, detail="Không giải mã được khung hình camera.")
        frame_meta = {"source": "webcam", "filename": file.filename}
    elif sim_index is not None:
        catalog = _get_sim_catalog()
        if sim_index < 0 or sim_index >= len(catalog):
            raise HTTPException(status_code=404, detail=f"Chỉ số khung hình không hợp lệ: {sim_index}")
        entry = catalog[sim_index]
        img_bgr = read_image_bgr(Path(entry["img_path"]))
        gt_boxes = entry["gt_boxes"]
        frame_meta = {
            "source": "simulation",
            "index": sim_index,
            "total": len(catalog),
            "filename": entry["filename"],
            "num_gt": entry["num_gt"],
        }
    else:
        raise HTTPException(status_code=400, detail="Cần cung cấp `file` khung hình hoặc `sim_index`.")

    loc = _get_localizer("yolo")
    clf = _get_classifier(model)
    proc = CameraFrameProcessor(
        config=BASE_CONFIG,
        classes_map=CLASSES_MAP,
        localizer_name="yolo",
        localizer=loc,
        classifier_name=model,
        classifier=clf,
        confidence_threshold=confidence_threshold,
    )
    proc.tracker = _get_session_tracker(session_id=session_id, reset=reset_tracker)

    cam_res = proc.process_bgr(
        frame_bgr=img_bgr,
        use_tracker=use_tracker,
        draw_hud=True,
        gt_boxes=gt_boxes if show_gt else None,
    )

    return {
        "model_key": model,
        "model_code": MODEL_META[model]["code"],
        "model_name": MODEL_META[model]["name"],
        "frame_meta": frame_meta,
        "annotated_image": _encode_bgr_data_uri(cam_res.annotated_bgr, max_dim=1120, as_jpeg=True, quality=84),
        "raw_boxes_count": int(cam_res.raw_boxes_count),
        "timings_ms": cam_res.timings_ms,
        "fps": cam_res.fps,
        "matched_iou_avg": cam_res.matched_iou_avg,
        "detections": _serialize_camera_detections(cam_res.detections),
    }


def _prune_old_video_jobs() -> None:
    """Giữ tối đa `MAX_VIDEO_JOBS` video tạm trên đĩa để tránh đầy ổ cứng."""
    while len(_VIDEO_JOBS) >= MAX_VIDEO_JOBS:
        _, old_job = _VIDEO_JOBS.popitem(last=False)
        old_job["stop_flag"] = True
        try:
            Path(old_job["path"]).unlink(missing_ok=True)
        except OSError:
            pass


@app.post("/api/camera/video")
async def api_camera_upload_video(file: UploadFile = File(...)) -> dict[str, Any]:
    """Tải lên tệp video hành trình (.mp4 / .avi / .mov / .webm) để phát trực tiếp qua MJPEG."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Chưa chọn tệp video.")
    ext = Path(file.filename).suffix.lower()
    if ext not in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ định dạng video MP4, AVI, MOV, MKV hoặc WEBM.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Tệp video tải lên rỗng.")
    if len(raw_bytes) > MAX_VIDEO_BYTES:
        raise HTTPException(status_code=413, detail="Video vượt quá giới hạn 80 MB.")

    _prune_old_video_jobs()
    job_id = uuid.uuid4().hex[:12]
    video_path = TMP_VIDEO_DIR / f"{job_id}{ext}"
    video_path.write_bytes(raw_bytes)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        video_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="OpenCV không đọc được codec video này (hãy thử MP4 H.264).")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if src_fps <= 1.0 or src_fps > 120.0:
        src_fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()

    _VIDEO_JOBS[job_id] = {
        "job_id": job_id,
        "filename": file.filename,
        "path": str(video_path),
        "total_frames": total_frames,
        "source_fps": round(src_fps, 2),
        "width": width,
        "height": height,
        "running": False,
        "done": False,
        "stop_flag": False,
        "frame_idx": 0,
        "processed_frames": 0,
        "fps": 0.0,
        "raw_boxes_count": 0,
        "detections_count": 0,
        "events": [],
    }
    return {
        "job_id": job_id,
        "filename": file.filename,
        "total_frames": total_frames,
        "source_fps": round(src_fps, 2),
        "width": width,
        "height": height,
    }


@app.get("/api/camera/video/{job_id}/stream")
def api_camera_video_stream(
    job_id: str,
    model: str = Query(default="mobilenetv2"),
    confidence_threshold: float = Query(default=0.65, ge=0.20, le=0.98),
    use_tracker: bool = Query(default=True),
    target_fps: float = Query(default=8.0, ge=1.0, le=30.0),
) -> StreamingResponse:
    """Phát luồng MJPEG (`multipart/x-mixed-replace`) xử lý từng khung hình video hành trình."""
    job = _VIDEO_JOBS.get(job_id)
    if not job or not Path(job["path"]).exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên video.")

    loc = _get_localizer("yolo")
    clf = _get_classifier(model)
    proc = CameraFrameProcessor(
        config=BASE_CONFIG,
        classes_map=CLASSES_MAP,
        localizer_name="yolo",
        localizer=loc,
        classifier_name=model,
        classifier=clf,
        confidence_threshold=confidence_threshold,
    )

    def _mjpeg_generator() -> Iterator[bytes]:
        job["running"] = True
        job["done"] = False
        job["stop_flag"] = False
        job["frame_idx"] = 0
        job["processed_frames"] = 0
        job["events"] = []

        cap = cv2.VideoCapture(job["path"])
        src_fps = float(job["source_fps"] or 25.0)
        stride = max(1, int(round(src_fps / max(target_fps, 1.0))))
        frame_i = 0

        try:
            while cap.isOpened() and not job["stop_flag"]:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                frame_i += 1
                if (frame_i - 1) % stride != 0:
                    continue

                cam_res = proc.process_bgr(
                    frame_bgr=frame_bgr,
                    use_tracker=use_tracker,
                    draw_hud=True,
                )

                out_bgr = cam_res.annotated_bgr
                job["frame_idx"] = frame_i
                job["processed_frames"] += 1
                job["fps"] = cam_res.fps
                job["raw_boxes_count"] = cam_res.raw_boxes_count
                job["detections_count"] = len(cam_res.detections)

                if cam_res.detections:
                    sec = round(frame_i / src_fps, 1)
                    for det in cam_res.detections:
                        p = det.prediction
                        job["events"].insert(
                            0,
                            {
                                "frame": frame_i,
                                "time_sec": sec,
                                "track_id": det.track_id,
                                "label_id": p.label_id,
                                "label_name": p.label_name,
                                "group_name": p.group_name,
                                "confidence_pct": round(p.confidence * 100.0, 1),
                                "crop_image": _encode_bgr_data_uri(det.crop_bgr, max_dim=88, as_jpeg=True, quality=82),
                            },
                        )
                    job["events"] = job["events"][:40]

                oh, ow = out_bgr.shape[:2]
                if ow > 1120:
                    sc = 1120.0 / ow
                    out_bgr = cv2.resize(out_bgr, (1120, max(1, int(oh * sc))), interpolation=cv2.INTER_AREA)

                enc_ok, buf = cv2.imencode(".jpg", out_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if not enc_ok:
                    continue
                jpg_bytes = buf.tobytes()
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpg_bytes)).encode("ascii") + b"\r\n\r\n"
                    + jpg_bytes
                    + b"\r\n"
                )
        finally:
            cap.release()
            job["running"] = False
            job["done"] = True

    return StreamingResponse(
        _mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/camera/video/{job_id}/status")
def api_camera_video_status(job_id: str) -> dict[str, Any]:
    """Lấy tiến độ, FPS và nhật ký biển báo đã phát hiện của phiên video đang chạy."""
    job = _VIDEO_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên video.")
    return {
        "job_id": job["job_id"],
        "running": job["running"],
        "done": job["done"],
        "frame_idx": job["frame_idx"],
        "total_frames": job["total_frames"],
        "processed_frames": job["processed_frames"],
        "fps": job["fps"],
        "raw_boxes_count": job["raw_boxes_count"],
        "detections_count": job["detections_count"],
        "events": job["events"],
    }


@app.post("/api/camera/video/{job_id}/stop")
def api_camera_video_stop(job_id: str) -> dict[str, Any]:
    """Dừng luồng xử lý video đang chạy."""
    job = _VIDEO_JOBS.get(job_id)
    if not job:
        return {"ok": True}
    job["stop_flag"] = True
    return {"ok": True}


# =============================================================================
# BẢNG SỐ LIỆU & BIỂU ĐỒ BÁO CÁO
# =============================================================================


def _read_csv_records(filename: str) -> list[dict[str, Any]]:
    p = TABLES_DIR / filename
    if not p.exists():
        return []
    df = pd.read_csv(p).astype(object)
    df = df.where(pd.notna(df), "")
    return df.to_dict(orient="records")


@app.get("/api/reports")
def api_reports() -> dict[str, Any]:
    """Trả về toàn bộ bảng số liệu và đường dẫn biểu đồ đánh giá từ `reports/`."""
    figure_catalog = {
        "overview": [
            ("fig_5_6_accuracy_fps_tradeoff.png", "Đánh đổi Accuracy – FPS – Dung lượng (CPU Windows)"),
            ("fig_5_1_resnet50_training_curves.png", "Đường cong huấn luyện M2: ResNet50 (2GĐ)"),
            ("fig_5_2_mobilenetv2_training_curves.png", "Đường cong huấn luyện M3: MobileNetV2 (2GĐ)"),
        ],
        "errors": [
            ("fig_5_4_confusion_matrix_4_groups.png", "Ma trận nhầm lẫn 4 nhóm biển QCVN 41 (M1–M2–M3)"),
            ("fig_5_3_confusion_matrix_52_classes.png", "Ma trận nhầm lẫn chuẩn hóa 52 lớp"),
            ("fig_5_5_correct_wrong_predictions.png", "Lưới ảnh dự đoán ĐÚNG & SAI (Phân tích lỗi)"),
            ("fig_5_8_gradcam_comparison.png", "Grad-CAM: Vùng ảnh chú ý (ResNet50 vs MobileNetV2)"),
        ],
        "robustness": [
            ("fig_5_7_robustness_curves.png", "Độ bền vững dưới 5 điều kiện nhiễu thực tế"),
        ],
        "ablation": [
            ("fig_5_9_ablation_chart.png", "Nghiên cứu triệt tiêu (Ablation) & Cải tiến"),
        ],
        "localizer": [
            ("fig_7_1_yolo_localizer_steps.png", "Định vị biển báo đường phố: YOLOv8n (1 lớp) + MobileNetV2"),
            ("fig_7_0_yolo_training_curves.png", "Đường cong huấn luyện bộ định vị YOLOv8n (1 lớp)"),
        ],
        "data": [
            ("fig_3_1_class_distribution.png", "Phân bố 52 lớp biển báo (EDA)"),
            ("fig_3_5_split_by_group.png", "Phân bổ Train/Val/Test theo 4 nhóm biển"),
            ("fig_2_1_denoise_comparison.png", "So sánh bộ lọc khử nhiễu"),
            ("fig_2_2_contrast_comparison.png", "So sánh tăng tương phản & Histogram kênh L"),
            ("fig_2_3_preprocessing_pipeline_steps.png", "Chuỗi ảnh trung gian tiền xử lý"),
            ("fig_2_4_safe_augmentation_examples.png", "Augmentation an toàn & Lý do cấm lật ngang"),
        ],
    }

    figures_out: dict[str, list[dict[str, str]]] = {}
    for group_key, items in figure_catalog.items():
        figures_out[group_key] = [
            {"filename": fn, "title": title, "url": f"/media/figures/{fn}"}
            for fn, title in items
            if (FIGURES_DIR / fn).exists()
        ]

    return {
        "model_comparison": _read_csv_records("table_5_2_model_comparison.csv"),
        "top_confused": _read_csv_records("table_5_3_top_confused_pairs.csv"),
        "ablation": _read_csv_records("table_5_5_ablation_and_improvements.csv"),
        "preprocessing_m1": _read_csv_records("table_5_1_preprocessing_comparison_m1.csv"),
        "localizer_iou": _read_csv_records("table_7_1_localizer_iou_eval.csv"),
        "figures": figures_out,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)
