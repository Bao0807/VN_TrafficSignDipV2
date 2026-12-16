"""
Động cơ xử lý luồng Camera hành trình giả lập & Ảnh đường phố (`src/camera.py`).

Kiến trúc bám sát đầu mối duy nhất `TrafficSignPipeline.process_frame()` (`src/pipeline.py`):
  - KHÔNG sửa mã nguồn tiền xử lý (`src/preprocessing.py`) hay mô hình (`src/classifiers/*`).
  - Ghép `YoloLocalizer` (`YOLOv8n` 1 lớp `traffic_sign`, chạy ONNX nhẹ trên CPU) + `BaseClassifier`
    (mặc định M3 `MobileNetV2`) + lọc ngưỡng tin cậy + bộ theo dõi đa khung hình theo IoU (`TemporalTracker`).
  - Vẽ khung màu theo 4 nhóm QCVN 41:2019 và nhãn tiếng Việt có dấu sắc nét bằng Pillow (`ImageDraw`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.data.eda import discover_image_label_pairs, parse_yolo_label_file
from src.localizers.geometry import compute_iou
from src.pipeline import BaseClassifier, BaseLocalizer, BBox, Prediction, TrafficSignPipeline
from src.utils import resolve_path

# Bảng màu RGB cho 4 nhóm biển báo QCVN 41:2019/BGTVT
GROUP_RGB: dict[str, tuple[int, int, int]] = {
    "Biển báo cấm": (220, 38, 38),         # Đỏ
    "Biển báo nguy hiểm": (217, 119, 6),   # Vàng cam đậm
    "Biển hiệu lệnh": (37, 99, 235),       # Xanh lam
    "Biển chỉ dẫn": (22, 163, 74),         # Xanh lục
}

_FONT_CACHE: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}

_CANDIDATE_FONTS = [
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\tahomabd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def _get_vn_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Nạp font TrueType hỗ trợ đầy đủ dấu tiếng Việt (cache trong RAM để vẽ < 2 ms/frame)."""
    key = max(11, int(size))
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    for path_str in _CANDIDATE_FONTS:
        p = Path(path_str)
        if p.exists():
            try:
                font = ImageFont.truetype(str(p), size=key)
                _FONT_CACHE[key] = font
                return font
            except OSError:
                continue
    font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


# =============================================================================
# BỘ THEO DÕI ĐA KHUNG HÌNH THEO IoU (TEMPORAL SMOOTHING TRACKER)
# =============================================================================


@dataclass
class TrackedSign:
    """Trạng thái một biển báo đang được theo dõi xuyên suốt nhiều khung hình liên tiếp."""

    track_id: int
    bbox: BBox
    prediction: Prediction
    hits: int = 1
    age: int = 0


class TemporalTracker:
    """
    Bộ lọc thời gian nhẹ theo chỉ số IoU giữa các khung hình liên tiếp.

    Nguyên lý:
      - Biển báo thật xuất hiện ổn định ở vị trí gần kề trong >= `min_hits` khung liên tiếp
        (mặc định 2 khung) và được làm mượt tọa độ bằng trung bình trượt hàm mũ (EMA).
      - Nhiễu thoáng qua chỉ xuất hiện 1 khung rồi biến mất -> bị loại sạch trên luồng video/webcam.
    """

    def __init__(
        self,
        min_hits: int = 2,
        iou_threshold: float = 0.30,
        max_age: int = 3,
        smooth_alpha: float = 0.70,
    ) -> None:
        self.min_hits = max(1, int(min_hits))
        self.iou_threshold = float(iou_threshold)
        self.max_age = max(0, int(max_age))
        self.smooth_alpha = float(smooth_alpha)
        self._tracks: list[TrackedSign] = []
        self._next_id = 1

    def reset(self) -> None:
        """Xóa toàn bộ lịch sử theo dõi khi chuyển nguồn video/camera."""
        self._tracks.clear()
        self._next_id = 1

    def update(
        self,
        detections: list[tuple[BBox, Prediction]],
    ) -> list[tuple[BBox, Prediction, int]]:
        """
        Cập nhật trạng thái theo dõi bằng danh sách `(BBox, Prediction)` của khung hình hiện tại.
        Trả về danh sách `(bbox_đã_làm_mượt, prediction, track_id)` đã xác nhận (`hits >= min_hits`).
        """
        for tr in self._tracks:
            tr.age += 1

        pairs: list[tuple[float, int, int]] = []
        for ti, tr in enumerate(self._tracks):
            t_tup = (float(tr.bbox.x1), float(tr.bbox.y1), float(tr.bbox.x2), float(tr.bbox.y2))
            for di, (db, dp) in enumerate(detections):
                d_tup = (float(db.x1), float(db.y1), float(db.x2), float(db.y2))
                iou = compute_iou(t_tup, d_tup)
                if iou >= self.iou_threshold:
                    bonus = 0.05 if tr.prediction.label_id == dp.label_id else 0.0
                    pairs.append((iou + bonus, ti, di))

        pairs.sort(key=lambda x: x[0], reverse=True)
        matched_t: set[int] = set()
        matched_d: set[int] = set()
        a = self.smooth_alpha

        for _, ti, di in pairs:
            if ti in matched_t or di in matched_d:
                continue
            matched_t.add(ti)
            matched_d.add(di)
            tr = self._tracks[ti]
            db, dp = detections[di]
            tr.bbox = BBox(
                x1=int(round(a * db.x1 + (1.0 - a) * tr.bbox.x1)),
                y1=int(round(a * db.y1 + (1.0 - a) * tr.bbox.y1)),
                x2=int(round(a * db.x2 + (1.0 - a) * tr.bbox.x2)),
                y2=int(round(a * db.y2 + (1.0 - a) * tr.bbox.y2)),
                score=db.score,
            )
            tr.prediction = dp
            tr.hits += 1
            tr.age = 0

        for di, (db, dp) in enumerate(detections):
            if di not in matched_d:
                self._tracks.append(
                    TrackedSign(
                        track_id=self._next_id,
                        bbox=db,
                        prediction=dp,
                        hits=1,
                        age=0,
                    )
                )
                self._next_id += 1

        self._tracks = [tr for tr in self._tracks if tr.age <= self.max_age]

        confirmed: list[tuple[BBox, Prediction, int]] = []
        for tr in self._tracks:
            if tr.age == 0 and tr.hits >= self.min_hits:
                confirmed.append((tr.bbox, tr.prediction, tr.track_id))
        return confirmed


# =============================================================================
# VẼ KHUNG & NHÃN TIẾNG VIỆT SẮC NÉT LÊN KHUNG HÌNH CAMERA
# =============================================================================


def annotate_frame(
    frame_bgr: np.ndarray,
    detections: list[tuple[BBox, Prediction, int]],
    fps: float = 0.0,
    raw_candidates_count: int = 0,
    gt_boxes: list[dict[str, Any]] | None = None,
    draw_hud: bool = True,
) -> np.ndarray:
    """
    Vẽ Bounding Box theo màu nhóm QCVN 41:2019, nhãn tiếng Việt có dấu (Pillow)
    và thanh HUD gọn góc trên trái lên bản sao của `frame_bgr`.
    """
    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img, mode="RGBA")

    stroke_w = max(2, min(4, int(round(min(h, w) / 240.0))))
    font_size = max(13, min(20, int(round(w / 68.0))))
    font = _get_vn_font(font_size)
    hud_font = _get_vn_font(max(13, font_size - 1))

    # 1. Nếu có Ground Truth (chế độ giả lập trên tập Test), vẽ khung xanh lá mảnh để đối chiếu IoU
    if gt_boxes:
        for g in gt_boxes:
            gx1, gy1, gx2, gy2 = int(g["x1"]), int(g["y1"]), int(g["x2"]), int(g["y2"])
            draw.rectangle([gx1, gy1, gx2, gy2], outline=(34, 197, 94, 235), width=max(2, stroke_w - 1))
            gt_tag = f"GT {int(g['class_id']):02d}"
            tb = draw.textbbox((0, 0), gt_tag, font=hud_font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            gy_tag = min(h - th - 4, gy2 + 2)
            draw.rectangle([gx1, gy_tag, min(w - 1, gx1 + tw + 8), gy_tag + th + 4], fill=(21, 128, 61, 210))
            draw.text((gx1 + 4, gy_tag + 1), gt_tag, fill=(255, 255, 255, 255), font=hud_font)

    # 2. Vẽ các biển báo đã xác nhận (màu theo nhóm QCVN 41:2019 + nhãn tiếng Việt đầy đủ)
    used_label_rects: list[tuple[int, int, int, int]] = []
    for bbox, pred, _track_id in detections:
        color = GROUP_RGB.get(pred.group_name, (30, 64, 175))
        draw.rectangle(
            [bbox.x1, bbox.y1, bbox.x2, bbox.y2],
            outline=(*color, 255),
            width=stroke_w + 1,
        )

        short_name = pred.label_name if len(pred.label_name) <= 32 else pred.label_name[:30].rstrip() + "…"
        label_text = f"[{pred.label_id:02d}] {short_name} • {pred.confidence * 100:.0f}%"
        tb = draw.textbbox((0, 0), label_text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad_x, pad_y = 7, 4
        box_w = tw + pad_x * 2
        box_h = th + pad_y * 2

        lx1 = max(2, min(bbox.x1, w - box_w - 2))
        ly1 = bbox.y1 - box_h - 3
        if ly1 < 38:
            ly1 = min(h - box_h - 2, bbox.y2 + 3)

        for _ in range(4):
            rect = (lx1, ly1, lx1 + box_w, ly1 + box_h)
            overlap = any(
                not (rect[2] <= r[0] or rect[0] >= r[2] or rect[3] <= r[1] or rect[1] >= r[3])
                for r in used_label_rects
            )
            if not overlap:
                break
            if ly1 - box_h - 2 >= 38:
                ly1 -= box_h + 2
            else:
                ly1 = min(h - box_h - 2, ly1 + box_h + 2)

        final_rect = (lx1, ly1, lx1 + box_w, ly1 + box_h)
        used_label_rects.append(final_rect)
        draw.rectangle(final_rect, fill=(*color, 232))
        draw.text((lx1 + pad_x, ly1 + pad_y - 1), label_text, fill=(255, 255, 255, 255), font=font)

    # 3. Thanh trạng thái HUD góc trên trái
    if draw_hud:
        hud_text = f"FPS: {fps:.1f}  |  Biển xác nhận: {len(detections)}  |  Khung YOLO: {raw_candidates_count}"
        tb = draw.textbbox((0, 0), hud_text, font=hud_font)
        hw = tb[2] - tb[0] + 20
        hh = tb[3] - tb[1] + 12
        draw.rectangle([10, 10, 10 + hw, 10 + hh], fill=(15, 23, 42, 200))
        draw.text((20, 15), hud_text, fill=(248, 250, 252, 255), font=hud_font)

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


# =============================================================================
# BỘ XỬ LÝ KHUNG HÌNH CAMERA ĐẦU CUỐI (DÙNG CHUNG CHO GIẢ LẬP, VIDEO, WEBCAM)
# =============================================================================


@dataclass
class CameraDetectionItem:
    """Thông tin gọn của một biển báo đã xác nhận trong khung hình."""

    track_id: int
    bbox: BBox
    prediction: Prediction
    crop_bgr: np.ndarray


@dataclass
class CameraFrameResult:
    """Kết quả đầu ra của một khung hình camera/đường phố."""

    annotated_bgr: np.ndarray
    detections: list[CameraDetectionItem] = field(default_factory=list)
    raw_boxes_count: int = 0
    timings_ms: dict[str, float] = field(default_factory=dict)
    fps: float = 0.0
    matched_iou_avg: float | None = None


class CameraFrameProcessor:
    """
    Bao bọc `TrafficSignPipeline(localizer="yolo")` + lọc ngưỡng tin cậy
    + `TemporalTracker` + vẽ khung tiếng Việt cho cả 3 nguồn Camera.
    """

    def __init__(
        self,
        config: dict[str, Any],
        classes_map: dict[int, dict[str, Any]],
        localizer_name: str | None = None,
        localizer: BaseLocalizer | None = None,
        classifier_name: str | None = None,
        classifier: BaseClassifier | None = None,
        confidence_threshold: float | None = None,
    ) -> None:
        cam_cfg = config.get("camera", {})
        loc_key = localizer_name or str(cam_cfg.get("default_localizer", "yolo"))
        clf_key = classifier_name or str(cam_cfg.get("default_classifier", "mobilenetv2"))
        self.confidence_threshold = float(
            confidence_threshold
            if confidence_threshold is not None
            else cam_cfg.get("confidence_threshold", 0.65)
        )
        self.pipeline = TrafficSignPipeline(
            config=config,
            localizer_name=loc_key,
            localizer=localizer,
            classifier_name=clf_key,
            classifier=classifier,
            classes_map=classes_map,
        )
        self.tracker = TemporalTracker(
            min_hits=int(cam_cfg.get("tracker_min_hits", 2)),
            iou_threshold=float(cam_cfg.get("tracker_iou_threshold", 0.30)),
            max_age=int(cam_cfg.get("tracker_max_age", 3)),
        )

    def reset_tracker(self) -> None:
        self.tracker.reset()

    def process_bgr(
        self,
        frame_bgr: np.ndarray,
        use_tracker: bool = True,
        draw_hud: bool = True,
        gt_boxes: list[dict[str, Any]] | None = None,
    ) -> CameraFrameResult:
        """Xử lý trọn vẹn 1 khung hình BGR đường phố -> ảnh đã vẽ nhãn + danh sách biển báo."""
        t_start = time.perf_counter()
        pipe_res = self.pipeline.process_frame(frame_bgr, return_intermediates=False)

        filtered_pairs: list[tuple[BBox, Prediction]] = [
            (b, p)
            for b, p in zip(pipe_res.boxes, pipe_res.predictions)
            if p.confidence >= self.confidence_threshold
        ]

        if use_tracker:
            confirmed = self.tracker.update(filtered_pairs)
        else:
            confirmed = [(b, p, idx + 1) for idx, (b, p) in enumerate(filtered_pairs)]

        total_ms = (time.perf_counter() - t_start) * 1000.0
        fps = round(1000.0 / max(total_ms, 1e-3), 1)

        annotated_bgr = annotate_frame(
            frame_bgr=frame_bgr,
            detections=confirmed,
            fps=fps,
            raw_candidates_count=len(pipe_res.boxes),
            gt_boxes=gt_boxes,
            draw_hud=draw_hud,
        )

        h, w = frame_bgr.shape[:2]
        items: list[CameraDetectionItem] = []
        for bbox, pred, tid in confirmed:
            x1, y1 = max(0, bbox.x1), max(0, bbox.y1)
            x2, y2 = min(w, bbox.x2), min(h, bbox.y2)
            crop = frame_bgr[y1:y2, x1:x2] if (x2 > x1 and y2 > y1) else frame_bgr
            items.append(CameraDetectionItem(track_id=tid, bbox=bbox, prediction=pred, crop_bgr=crop))

        matched_iou_avg: float | None = None
        if gt_boxes and confirmed:
            ious: list[float] = []
            for g in gt_boxes:
                g_tup = (float(g["x1"]), float(g["y1"]), float(g["x2"]), float(g["y2"]))
                best = max(
                    compute_iou(g_tup, (float(b.x1), float(b.y1), float(b.x2), float(b.y2)))
                    for b, _, _ in confirmed
                )
                if best >= 0.30:
                    ious.append(best)
            if ious:
                matched_iou_avg = round(float(np.mean(ious)), 3)

        timings = dict(pipe_res.timings_ms)
        timings["total_ms"] = round(total_ms, 2)

        return CameraFrameResult(
            annotated_bgr=annotated_bgr,
            detections=items,
            raw_boxes_count=len(pipe_res.boxes),
            timings_ms=timings,
            fps=fps,
            matched_iou_avg=matched_iou_avg,
        )


# =============================================================================
# DANH SÁCH KHUNG HÌNH ĐƯỜNG PHỐ TẬP TEST CHO CHẾ ĐỘ GIẢ LẬP 1-CLICK
# =============================================================================


def _load_bundled_street_samples(
    config: dict[str, Any],
    max_frames: int = 40,
) -> list[dict[str, Any]]:
    """
    Nạp bộ khung hình đường phố Test đóng gói sẵn tại `data/street_samples/`
    (dùng tự động khi triển khai trên Cloud / máy không có sẵn toàn bộ `data/raw/`).
    """
    street_dir = resolve_path(config["paths"].get("street_samples_dir", "data/street_samples"))
    manifest_path = street_dir / "street_manifest.json"
    if not manifest_path.exists():
        return []
    try:
        items = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []

    catalog: list[dict[str, Any]] = []
    for item in items:
        filename = str(item.get("filename", ""))
        img_p = street_dir / filename
        if not filename or not img_p.exists():
            continue
        catalog.append(
            {
                "key": str(item.get("key", filename)),
                "filename": filename,
                "img_path": str(img_p),
                "width": int(item.get("width", 0)),
                "height": int(item.get("height", 0)),
                "num_gt": int(item.get("num_gt", len(item.get("gt_boxes", [])))),
                "num_clear": int(item.get("num_clear", len(item.get("gt_boxes", [])))),
                "gt_boxes": list(item.get("gt_boxes", [])),
            }
        )
        if len(catalog) >= max_frames:
            break
    return catalog


def build_test_simulation_catalog(
    config: dict[str, Any],
    max_frames: int = 40,
) -> list[dict[str, Any]]:
    """
    Tuyển chọn chuỗi khung hình đường phố thực tế từ tập TEST gốc (`data/raw/`) theo thứ tự
    tên tệp tăng dần (giữ đúng mạch chuyển động camera hành trình) để giả lập 1-click.
    Nếu không có `data/raw/` (ví dụ khi deploy lên Cloud), tự động nạp từ `data/street_samples/`.
    """
    raw_dir = resolve_path(config["paths"]["raw_dir"])
    proc_dir = resolve_path(config["paths"]["processed_dir"])
    split_file = proc_dir / "split_images.json"
    if not raw_dir.exists() or not split_file.exists():
        return _load_bundled_street_samples(config, max_frames=max_frames)

    split_data = json.loads(split_file.read_text(encoding="utf-8"))
    test_rels: list[str] = sorted(split_data.get("test", []))
    if not test_rels:
        return _load_bundled_street_samples(config, max_frames=max_frames)

    _, pairs, _ = discover_image_label_pairs(raw_dir)
    rel_lookup = {img_p.relative_to(raw_dir).as_posix(): (img_p, lbl_p) for img_p, lbl_p in pairs.items()}

    qualified: list[dict[str, Any]] = []
    for rel_key in test_rels:
        if rel_key not in rel_lookup:
            continue
        img_p, lbl_p = rel_lookup[rel_key]
        if lbl_p is None:
            continue
        try:
            with Image.open(img_p) as im:
                w, h = im.size
        except OSError:
            continue
        anns, _, _ = parse_yolo_label_file(lbl_p, img_w=w, img_h=h)
        if not anns:
            continue
        clear_signs = [a for a in anns if min(a["bbox_w"], a["bbox_h"]) >= 36.0]
        if not clear_signs:
            continue
        qualified.append(
            {
                "key": rel_key,
                "filename": img_p.name,
                "img_path": str(img_p),
                "width": int(w),
                "height": int(h),
                "num_gt": len(anns),
                "num_clear": len(clear_signs),
                "gt_boxes": anns,
            }
        )

    if not qualified:
        return _load_bundled_street_samples(config, max_frames=max_frames)

    if len(qualified) <= max_frames:
        return qualified

    best_start = 0
    best_score = -1
    for i in range(len(qualified) - max_frames + 1):
        score = sum(item["num_clear"] for item in qualified[i : i + max_frames])
        if score > best_score:
            best_score = score
            best_start = i
    return qualified[best_start : best_start + max_frames]
