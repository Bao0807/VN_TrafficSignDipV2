"""
Đánh giá định lượng bộ định vị `HSVContourLocalizer` bằng chỉ số IoU trên đúng
478 ảnh toàn cảnh đường phố tập TEST gốc trong `data/raw/` (theo `split_images.json`).

Đo hai cấp độ minh bạch cho báo cáo (Chương 7):
  1. Định vị thuần túy (`HSVContourLocalizer`): Recall, Precision @ IoU >= 0.3 / 0.5,
     Mean IoU của các cặp khớp, số ứng viên/ảnh và thời gian định vị (ms/ảnh).
  2. Đầu cuối nối tiếp (`HSVContourLocalizer` + `MobileNetV2`, lọc theo ngưỡng `camera.confidence_threshold`):
     đo mức cải thiện Precision nhờ loại bỏ ứng viên nền giả và độ chính xác phân loại
     trên các biển báo định vị đúng.

Xuất:
  - `reports/tables/table_7_1_localizer_iou_eval.csv`
  - `reports/figures/fig_7_1_hsv_localizer_steps.png`
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.eda import discover_image_label_pairs, parse_yolo_label_file
from src.localizers.hsv_contour import HSVContourLocalizer, compute_iou
from src.pipeline import BBox, TrafficSignPipeline
from src.utils import load_classes, load_config, read_image_bgr, resolve_path


def _match_boxes_greedy(
    gt_boxes: list[dict[str, Any]],
    pred_boxes: list[BBox],
    iou_thresh: float,
) -> tuple[int, list[float], list[tuple[int, int, float]]]:
    """
    Ghép cặp tham lam 1-1 giữa `gt_boxes` và `pred_boxes` theo IoU giảm dần.
    Trả về `(num_tp, matched_ious, matched_pairs[(gt_idx, pred_idx, iou)])`.
    """
    if not gt_boxes or not pred_boxes:
        return 0, [], []

    pairs: list[tuple[float, int, int]] = []
    for gi, g in enumerate(gt_boxes):
        g_tup = (float(g["x1"]), float(g["y1"]), float(g["x2"]), float(g["y2"]))
        for pi, p in enumerate(pred_boxes):
            p_tup = (float(p.x1), float(p.y1), float(p.x2), float(p.y2))
            iou = compute_iou(g_tup, p_tup)
            if iou >= iou_thresh:
                pairs.append((iou, gi, pi))

    pairs.sort(key=lambda x: x[0], reverse=True)
    used_g: set[int] = set()
    used_p: set[int] = set()
    matched_ious: list[float] = []
    matched_pairs: list[tuple[int, int, float]] = []

    for iou, gi, pi in pairs:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        matched_ious.append(iou)
        matched_pairs.append((gi, pi, iou))

    return len(matched_pairs), matched_ious, matched_pairs


def _plot_hsv_localizer_showcase(
    examples: list[dict[str, Any]],
    save_path: Path,
) -> None:
    """Hình 7.1: Minh họa 3 ảnh đường phố Test gốc (Ảnh gốc + GT/Pred | Mặt nạ HSV | Crop khớp)."""
    if not examples:
        return
    rows = len(examples)
    fig, axes = plt.subplots(rows, 3, figsize=(16, 4.2 * rows))
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, ex in enumerate(examples):
        img_rgb = cv2.cvtColor(ex["img_bgr"], cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]
        thick = max(2, int(min(h, w) / 220))

        # Cột 1: Ảnh gốc vẽ GT (xanh lá) và Dự đoán HSV (đỏ)
        vis_gt_pred = img_rgb.copy()
        for g in ex["gt_boxes"]:
            cv2.rectangle(
                vis_gt_pred,
                (int(g["x1"]), int(g["y1"])),
                (int(g["x2"]), int(g["y2"])),
                (34, 197, 94),
                thick,
            )
        for b in ex["raw_pred_boxes"]:
            cv2.rectangle(vis_gt_pred, (b.x1, b.y1), (b.x2, b.y2), (239, 68, 68), thick)

        axes[r, 0].imshow(vis_gt_pred)
        axes[r, 0].set_title(
            f"{ex['image_name']} — GT (Xanh lá: {len(ex['gt_boxes'])}) vs HSV (Đỏ: {len(ex['raw_pred_boxes'])})",
            fontsize=9.5,
            fontweight="bold",
        )
        axes[r, 0].axis("off")

        # Cột 2: Mặt nạ màu HSV tổng hợp (Đỏ / Xanh lam / Vàng sau Morphology)
        mask_rgb = cv2.cvtColor(ex["mask_vis_bgr"], cv2.COLOR_BGR2RGB)
        axes[r, 1].imshow(mask_rgb)
        axes[r, 1].set_title("Mặt nạ 3 màu HSV (Đỏ / Xanh / Vàng) sau Morphology", fontsize=9.5)
        axes[r, 1].axis("off")

        # Cột 3: Kết quả sau khi lọc qua M3 MobileNetV2 (conf >= ngưỡng)
        vis_final = img_rgb.copy()
        font_scale = max(0.48, min(0.70, w / 1900.0))
        font_thick = max(1, thick - 1)
        for idx_p, (b, pred) in enumerate(ex["accepted_preds"]):
            cv2.rectangle(vis_final, (b.x1, b.y1), (b.x2, b.y2), (30, 64, 175), thick + 1)
            tag = f"ID:{pred.label_id:02d} {pred.confidence*100:.0f}%"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)
            # Xen kẽ đặt nhãn phía trên hoặc dưới khung để giảm chồng lấp khi nhiều biển sát nhau
            tx = max(2, min(b.x1, w - tw - 6))
            ty_top = b.y1 - 6 if (idx_p % 2 == 0 and b.y1 > th + 12) else min(h - 4, b.y2 + th + 6)
            cv2.rectangle(vis_final, (tx - 2, ty_top - th - 4), (tx + tw + 4, ty_top + 3), (15, 23, 42), -1)
            cv2.putText(
                vis_final,
                tag,
                (tx + 1, ty_top - 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                font_thick,
                cv2.LINE_AA,
            )
        axes[r, 2].imshow(vis_final)
        axes[r, 2].set_title(
            f"Sau lọc MobileNetV2 (giữ {len(ex['accepted_preds'])} biển | Mean IoU={ex['mean_iou']:.2f})",
            fontsize=9.5,
            fontweight="bold",
        )
        axes[r, 2].axis("off")

    fig.suptitle(
        "Minh họa bộ định vị HSVContourLocalizer + MobileNetV2 trên ảnh đường phố tập Test gốc",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=165, bbox_inches="tight")
    plt.close(fig)


def evaluate_hsv_localizer_on_test(
    config_path: str | Path = "configs/config.yaml",
    split_name: str = "test",
) -> pd.DataFrame:
    """Chạy đánh giá IoU của `HSVContourLocalizer` và chuỗi đầu cuối với `MobileNetV2`."""
    cfg = load_config(config_path)
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    tables_dir = resolve_path(cfg["paths"]["tables_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    classes_map = load_classes(cfg["paths"]["classes_file"])

    split_json = proc_dir / "split_images.json"
    split_map = json.loads(split_json.read_text(encoding="utf-8"))
    target_rel_images: list[str] = split_map[split_name]

    _, pairs, _ = discover_image_label_pairs(raw_dir)
    # Bản đồ rel_path -> (img_path, label_path)
    rel_lookup: dict[str, tuple[Path, Path | None]] = {
        img_p.relative_to(raw_dir).as_posix(): (img_p, lbl_p) for img_p, lbl_p in pairs.items()
    }

    cam_conf_thresh = float(cfg.get("camera", {}).get("confidence_threshold", 0.80))
    pipe = TrafficSignPipeline(
        config=cfg,
        localizer_name="hsv_contour",
        classifier_name="mobilenetv2",
        classes_map=classes_map,
    )
    localizer: HSVContourLocalizer = pipe.localizer  # type: ignore[assignment]

    # Thống kê cấp độ 1: Raw HSVContourLocalizer (tất cả GT và GT kích thước vừa/lớn >= 28 px)
    total_gt_all = 0
    total_gt_ge28 = 0
    total_raw_preds = 0
    tp_raw_50 = 0
    tp_raw_30 = 0
    tp_raw_ge28_50 = 0
    ious_raw_50: list[float] = []
    ious_raw_30: list[float] = []
    loc_times_ms: list[float] = []

    # Thống kê cấp độ 2: End-to-End HSVContourLocalizer + MobileNetV2 (lọc conf >= cam_conf_thresh)
    total_e2e_preds = 0
    tp_e2e_50 = 0
    tp_e2e_30 = 0
    e2e_correct_cls_50 = 0
    e2e_correct_cls_30 = 0
    e2e_times_ms: list[float] = []

    showcase_candidates: list[dict[str, Any]] = []

    print(f"Đang đánh giá HSVContourLocalizer trên {len(target_rel_images)} ảnh đường phố tập {split_name.upper()}...")
    for rel_key in target_rel_images:
        if rel_key not in rel_lookup:
            continue
        img_path, lbl_path = rel_lookup[rel_key]
        if lbl_path is None:
            continue

        img_bgr = read_image_bgr(img_path)
        h, w = img_bgr.shape[:2]
        anns, _, _ = parse_yolo_label_file(lbl_path, img_w=w, img_h=h)
        if not anns:
            continue

        gt_all = anns
        gt_ge28 = [a for a in anns if min(a["bbox_w"], a["bbox_h"]) >= 28.0]
        total_gt_all += len(gt_all)
        total_gt_ge28 += len(gt_ge28)

        # Chạy đầy đủ pipeline (Localizer -> Crop -> Preprocessor -> MobileNetV2)
        t0 = time.perf_counter()
        res = pipe.process_frame(img_bgr, return_intermediates=False)
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        loc_times_ms.append(res.timings_ms["localize_ms"])
        e2e_times_ms.append(e2e_ms)

        raw_boxes = res.boxes
        total_raw_preds += len(raw_boxes)

        tp50, ious50, _ = _match_boxes_greedy(gt_all, raw_boxes, iou_thresh=0.50)
        tp30, ious30, _ = _match_boxes_greedy(gt_all, raw_boxes, iou_thresh=0.30)
        tp_ge28, _, _ = _match_boxes_greedy(gt_ge28, raw_boxes, iou_thresh=0.50)

        tp_raw_50 += tp50
        tp_raw_30 += tp30
        tp_raw_ge28_50 += tp_ge28
        ious_raw_50.extend(ious50)
        ious_raw_30.extend(ious30)

        # Lọc theo ngưỡng tin cậy của MobileNetV2 (chống báo giả)
        accepted_pairs = [
            (b, p) for b, p in zip(res.boxes, res.predictions) if p.confidence >= cam_conf_thresh
        ]
        acc_boxes = [b for b, _ in accepted_pairs]
        acc_preds = [p for _, p in accepted_pairs]
        total_e2e_preds += len(acc_boxes)

        etp50, eious50, mp50 = _match_boxes_greedy(gt_all, acc_boxes, iou_thresh=0.50)
        etp30, _, mp30 = _match_boxes_greedy(gt_all, acc_boxes, iou_thresh=0.30)
        tp_e2e_50 += etp50
        tp_e2e_30 += etp30

        for gi, pi, _ in mp50:
            if int(gt_all[gi]["class_id"]) == int(acc_preds[pi].label_id):
                e2e_correct_cls_50 += 1
        for gi, pi, _ in mp30:
            if int(gt_all[gi]["class_id"]) == int(acc_preds[pi].label_id):
                e2e_correct_cls_30 += 1

        # Chọn vài ảnh đẹp có >= 2 biển khớp đúng để minh họa Hình 7.1
        if etp50 >= 2 and len(showcase_candidates) < 6:
            showcase_candidates.append(
                {
                    "image_name": img_path.name,
                    "img_bgr": img_bgr,
                    "gt_boxes": gt_all,
                    "raw_pred_boxes": raw_boxes,
                    "mask_vis_bgr": localizer.last_debug_masks["combined_vis"].copy(),
                    "accepted_preds": accepted_pairs,
                    "mean_iou": float(np.mean(eious50)) if eious50 else 0.0,
                    "score_sort": etp50 + (float(np.mean(eious50)) if eious50 else 0.0),
                }
            )

    n_imgs = len(loc_times_ms)
    rows = [
        {
            "stage": "HSVContourLocalizer thuần (IoU >= 0.50, mọi biển)",
            "num_images": n_imgs,
            "total_gt": total_gt_all,
            "total_predicted_boxes": total_raw_preds,
            "matched_tp": tp_raw_50,
            "recall_pct": round(100.0 * tp_raw_50 / max(1, total_gt_all), 2),
            "precision_pct": round(100.0 * tp_raw_50 / max(1, total_raw_preds), 2),
            "mean_iou": round(float(np.mean(ious_raw_50)), 3) if ious_raw_50 else 0.0,
            "cls_acc_on_matched_pct": None,
            "avg_time_ms": round(float(np.mean(loc_times_ms)), 2),
        },
        {
            "stage": "HSVContourLocalizer thuần (IoU >= 0.50, biển >= 28 px)",
            "num_images": n_imgs,
            "total_gt": total_gt_ge28,
            "total_predicted_boxes": total_raw_preds,
            "matched_tp": tp_raw_ge28_50,
            "recall_pct": round(100.0 * tp_raw_ge28_50 / max(1, total_gt_ge28), 2),
            "precision_pct": round(100.0 * tp_raw_ge28_50 / max(1, total_raw_preds), 2),
            "mean_iou": round(float(np.mean(ious_raw_50)), 3) if ious_raw_50 else 0.0,
            "cls_acc_on_matched_pct": None,
            "avg_time_ms": round(float(np.mean(loc_times_ms)), 2),
        },
        {
            "stage": "HSVContourLocalizer thuần (IoU >= 0.30, mọi biển)",
            "num_images": n_imgs,
            "total_gt": total_gt_all,
            "total_predicted_boxes": total_raw_preds,
            "matched_tp": tp_raw_30,
            "recall_pct": round(100.0 * tp_raw_30 / max(1, total_gt_all), 2),
            "precision_pct": round(100.0 * tp_raw_30 / max(1, total_raw_preds), 2),
            "mean_iou": round(float(np.mean(ious_raw_30)), 3) if ious_raw_30 else 0.0,
            "cls_acc_on_matched_pct": None,
            "avg_time_ms": round(float(np.mean(loc_times_ms)), 2),
        },
        {
            "stage": f"End-to-End HSV + MobileNetV2 (conf >= {int(cam_conf_thresh*100)}%, IoU >= 0.50)",
            "num_images": n_imgs,
            "total_gt": total_gt_all,
            "total_predicted_boxes": total_e2e_preds,
            "matched_tp": tp_e2e_50,
            "recall_pct": round(100.0 * tp_e2e_50 / max(1, total_gt_all), 2),
            "precision_pct": round(100.0 * tp_e2e_50 / max(1, total_e2e_preds), 2),
            "mean_iou": round(float(np.mean(ious_raw_50)), 3) if ious_raw_50 else 0.0,
            "cls_acc_on_matched_pct": round(100.0 * e2e_correct_cls_50 / max(1, tp_e2e_50), 2),
            "avg_time_ms": round(float(np.mean(e2e_times_ms)), 2),
        },
        {
            "stage": f"End-to-End HSV + MobileNetV2 (conf >= {int(cam_conf_thresh*100)}%, IoU >= 0.30)",
            "num_images": n_imgs,
            "total_gt": total_gt_all,
            "total_predicted_boxes": total_e2e_preds,
            "matched_tp": tp_e2e_30,
            "recall_pct": round(100.0 * tp_e2e_30 / max(1, total_gt_all), 2),
            "precision_pct": round(100.0 * tp_e2e_30 / max(1, total_e2e_preds), 2),
            "mean_iou": round(float(np.mean(ious_raw_30)), 3) if ious_raw_30 else 0.0,
            "cls_acc_on_matched_pct": round(100.0 * e2e_correct_cls_30 / max(1, tp_e2e_30), 2),
            "avg_time_ms": round(float(np.mean(e2e_times_ms)), 2),
        },
    ]

    df_out = pd.DataFrame(rows)
    tables_dir.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(tables_dir / "table_7_1_localizer_iou_eval.csv", index=False, encoding="utf-8-sig")

    # Vẽ Hình 7.1 minh họa 3 ảnh đường phố rõ nét nhất
    showcase_candidates.sort(key=lambda x: x["score_sort"], reverse=True)
    _plot_hsv_localizer_showcase(
        showcase_candidates[:3],
        save_path=figures_dir / "fig_7_1_hsv_localizer_steps.png",
    )

    print("\n" + "=" * 78)
    print(f"KẾT QUẢ ĐÁNH GIÁ ĐỊNH VỊ (IoU) TRÊN {n_imgs} ẢNH ĐƯỜNG PHỐ TẬP {split_name.upper()}")
    print("=" * 78)
    print(df_out.to_string(index=False))
    print("=" * 78)
    return df_out


if __name__ == "__main__":
    evaluate_hsv_localizer_on_test()
