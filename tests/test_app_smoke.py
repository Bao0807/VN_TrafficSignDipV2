"""
Kiểm thử toàn diện cho ứng dụng Web App FastAPI (`app/main.py` & `app/static/`):
- Giao diện chính `/` và tài nguyên tĩnh `/static/styles.css`, `/static/app.js`
- `/api/health`, `/api/samples` (đủ 52/52 lớp), `/api/reports`
- `/api/predict` cho cả 2 chế độ: `full_image` (biển cắt) và `yolo` (ảnh đường phố)
- `/api/compare` chạy song song cả 3 mô hình trên cùng 1 ảnh
- `/api/camera/sim-frames`, `/api/camera/sim-thumb/{idx}`, `/api/camera/frame`
- `/api/camera/video`, `/api/camera/video/{job_id}/stream`, `/api/camera/video/{job_id}/status`
"""

from __future__ import annotations

import asyncio
import io
from pathlib import Path

import cv2
from fastapi import UploadFile
import numpy as np

import app.main as app_main
from app.main import (
    api_camera_frame,
    api_camera_sim_frames,
    api_camera_sim_thumb,
    api_camera_upload_video,
    api_camera_video_status,
    api_camera_video_stop,
    api_camera_video_stream,
    api_compare,
    api_health,
    api_predict,
    api_reports,
    api_samples,
    serve_home,
)
from src.pipeline import BaseLocalizer, BBox


class _StubStreetLocalizer(BaseLocalizer):
    """Bộ định vị giả lập dùng khi môi trường test chưa tải tệp `yolo_sign_localizer.onnx`."""

    def locate(self, img: np.ndarray) -> list[BBox]:
        h, w = img.shape[:2]
        cx, cy = int(w * 0.47), int(h * 0.39)
        r = max(24, int(min(h, w) * 0.14))
        return [BBox(max(0, cx - r), max(0, cy - r), min(w, cx + r), min(h, cy + r), score=0.93)]


def _make_synthetic_street_bgr() -> np.ndarray:
    scene = np.full((360, 640, 3), (175, 170, 165), dtype=np.uint8)
    cv2.circle(scene, (300, 140), 42, (25, 25, 225), -1)
    cv2.rectangle(scene, (270, 130), (330, 150), (245, 245, 245), -1)
    return scene


def _ensure_yolo_localizer_for_test() -> bool:
    """Nếu chưa có weights ONNX thật thì gắn tạm StubLocalizer vào cache (trả về True nếu cần hoàn tác)."""
    if app_main.api_health()["yolo_ready"]:
        return False
    app_main._LOCALIZER_CACHE["yolo"] = _StubStreetLocalizer()
    return True


def test_static_assets_and_home() -> None:
    root = Path(__file__).resolve().parent.parent
    for fname in ("index.html", "styles.css", "app.js"):
        assert (root / "app" / "static" / fname).exists()
    resp = serve_home()
    assert resp.path.endswith("index.html")


def test_api_health_samples_reports() -> None:
    health = api_health()
    assert health["status"] == "ok"
    assert health["num_classes"] == 52
    assert len(health["models"]) == 3
    assert health["localizers"] == ["full_image", "yolo"]
    assert "yolo_ready" in health

    samples = api_samples()
    assert len(samples["samples"]) == 52
    assert {int(s["class_id"]) for s in samples["samples"]} == set(range(52))

    reports = api_reports()
    assert len(reports["model_comparison"]) == 3
    assert len(reports["figures"]["overview"]) >= 1


def test_api_predict_and_compare_end_to_end() -> None:
    samples = api_samples()["samples"]
    first_sample = samples[0]["filename"]

    res_m3 = asyncio.run(
        api_predict(
            file=None,
            sample_filename=first_sample,
            street_sim_index=None,
            localizer="full_image",
            model="mobilenetv2",
            denoise=True,
            clahe=True,
            confidence_threshold=0.60,
            include_gradcam=True,
        )
    )
    assert res_m3["mode"] == "full_image"
    assert res_m3["model_key"] == "mobilenetv2"
    assert len(res_m3["steps"]) == 5
    assert len(res_m3["prediction"]["top_k"]) == 3
    assert res_m3["gradcam"] is not None
    assert res_m3["timings_ms"]["total_ms"] < 1000.0

    res_m1 = asyncio.run(
        api_predict(
            file=None,
            sample_filename=first_sample,
            street_sim_index=None,
            localizer="full_image",
            model="hog_svm",
            denoise=True,
            clahe=True,
            confidence_threshold=0.60,
            include_gradcam=True,
        )
    )
    assert res_m1["model_key"] == "hog_svm"
    assert res_m1["gradcam"] is None
    assert res_m1["timings_ms"]["total_ms"] < 1000.0

    cmp_res = asyncio.run(
        api_compare(
            file=None,
            sample_filename=first_sample,
            denoise=True,
            clahe=True,
            confidence_threshold=0.60,
        )
    )
    assert len(cmp_res["results"]) == 3
    assert {r["model_key"] for r in cmp_res["results"]} == {"hog_svm", "resnet50", "mobilenetv2"}


def test_api_street_mode_and_camera_simulation() -> None:
    sim_list = api_camera_sim_frames()
    assert sim_list["total"] >= 1
    thumb_resp = api_camera_sim_thumb(0)
    assert thumb_resp.media_type == "image/jpeg"
    assert len(thumb_resp.body) > 100

    injected = _ensure_yolo_localizer_for_test()
    try:
        # 1. Chế độ Ảnh đường phố trên View 1 (`localizer="yolo"`)
        street_res = asyncio.run(
            api_predict(
                file=None,
                sample_filename=None,
                street_sim_index=0,
                localizer="yolo",
                model="mobilenetv2",
                denoise=True,
                clahe=True,
                confidence_threshold=0.50,
                include_gradcam=False,
            )
        )
        assert street_res["mode"] == "yolo"
        assert street_res["annotated_image"].startswith("data:image/jpeg;base64,")
        assert "hsv_mask_image" not in street_res
        assert street_res["raw_boxes_count"] >= 1

        # 2. Chế độ Giả lập Camera trên khung hình tập Test (có GT)
        cam_res = asyncio.run(
            api_camera_frame(
                file=None,
                sim_index=0,
                model="mobilenetv2",
                confidence_threshold=0.50,
                use_tracker=False,
                show_gt=True,
                session_id="test_sim",
                reset_tracker=True,
            )
        )
        assert cam_res["annotated_image"].startswith("data:image/jpeg;base64,")
        assert "hsv_mask_image" not in cam_res
        assert cam_res["fps"] > 0

        # 3. Chế độ Webcam trực tiếp (2 khung liên tiếp có TemporalTracker)
        scene = _make_synthetic_street_bgr()
        ok, buf = cv2.imencode(".jpg", scene)
        assert ok
        jpg_bytes = buf.tobytes()

        f1 = UploadFile(filename="frame1.jpg", file=io.BytesIO(jpg_bytes))
        r1 = asyncio.run(
            api_camera_frame(
                file=f1,
                sim_index=None,
                model="mobilenetv2",
                confidence_threshold=0.50,
                use_tracker=True,
                show_gt=False,
                session_id="test_webcam_trk",
                reset_tracker=True,
            )
        )
        assert len(r1["detections"]) == 0  # min_hits = 2

        f2 = UploadFile(filename="frame2.jpg", file=io.BytesIO(jpg_bytes))
        r2 = asyncio.run(
            api_camera_frame(
                file=f2,
                sim_index=None,
                model="mobilenetv2",
                confidence_threshold=0.50,
                use_tracker=True,
                show_gt=False,
                session_id="test_webcam_trk",
                reset_tracker=False,
            )
        )
        assert len(r2["detections"]) >= 1
    finally:
        if injected:
            app_main._LOCALIZER_CACHE.pop("yolo", None)


def test_api_camera_video_upload_and_mjpeg_stream(tmp_path: Path) -> None:
    vid_path = tmp_path / "mini_dashcam.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(vid_path), fourcc, 10.0, (640, 360))
    frame = _make_synthetic_street_bgr()
    for _ in range(3):
        writer.write(frame)
    writer.release()

    vid_bytes = vid_path.read_bytes()
    up = UploadFile(filename="mini_dashcam.avi", file=io.BytesIO(vid_bytes))
    meta = asyncio.run(api_camera_upload_video(file=up))
    job_id = meta["job_id"]
    assert meta["total_frames"] == 3

    injected = _ensure_yolo_localizer_for_test()
    try:
        stream_resp = api_camera_video_stream(
            job_id=job_id,
            model="mobilenetv2",
            confidence_threshold=0.50,
            use_tracker=True,
            target_fps=10.0,
        )

        async def _collect() -> list[bytes]:
            chunks: list[bytes] = []
            async for chunk in stream_resp.body_iterator:
                chunks.append(chunk if isinstance(chunk, bytes) else chunk.encode("utf-8"))
            return chunks

        chunks = asyncio.run(_collect())
        assert len(chunks) == 3
        assert chunks[0].startswith(b"--frame\r\nContent-Type: image/jpeg")

        st = api_camera_video_status(job_id)
        assert st["done"] is True
        assert st["processed_frames"] == 3
        assert len(st["events"]) >= 1
        assert api_camera_video_stop(job_id)["ok"] is True
    finally:
        if injected:
            app_main._LOCALIZER_CACHE.pop("yolo", None)
