"""
Kịch bản tạo bộ dữ liệu phân loại (Classification) từ bộ ảnh toàn cảnh + bbox YOLO gốc.

Nguyên tắc bắt buộc tuân thủ:
1. GIỮ NGUYÊN ảnh toàn cảnh và nhãn bbox trong `data/raw/` (không chỉnh sửa, không xóa),
   để sau này đánh giá bước định vị biển báo (IoU) cho phần camera giả lập.
2. Chia Train / Val / Test = 70 / 15 / 15 theo ẢNH GỐC (không chia theo ảnh crop),
   dùng thuật toán phân tầng lặp đa nhãn (Iterative Multi-Label Stratification) với seed = 42,
   nhằm:
   - Ngăn tuyệt đối rò rỉ dữ liệu (các biển trong cùng 1 ảnh luôn nằm cùng 1 tập).
   - Bảo đảm cả 52 lớp (kể cả 3 lớp hiếm 3, 5, 11 mẫu) đều xuất hiện ở cả Train, Val và Test.
3. Crop từng biển báo theo bbox có nới rộng biên (12% mỗi chiều, kẹp trong khung ảnh),
   lưu định dạng PNG không nén tại `data/processed/<split>/<class_id:02d>/*.png`.
4. Xuất bảng thống kê (`table_3_1`, `table_3_2`, `prepare_dataset_summary.json`), biểu đồ
   phân bố 4 nhóm biển QCVN 41:2019 và bộ ảnh mẫu nhanh (`data/samples/`) cho demo.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.eda import (
    _plot_cropped_samples_grid,
    discover_image_label_pairs,
    parse_yolo_label_file,
)
from src.utils import (
    load_classes,
    load_config,
    read_image_bgr,
    resolve_path,
    set_global_seed,
    write_image_bgr,
)


def iterative_stratified_image_split(
    image_to_classes: dict[str, Counter[int]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, str]:
    """
    Chia tập Train/Val/Test ở mức ẢNH GỐC cho dữ liệu đa nhãn (mỗi ảnh có thể chứa nhiều biển).

    Thuật toán (Iterative Multi-Label Stratification):
    - Xử lý lần lượt từ lớp có ít ảnh chưa phân bổ nhất (lớp hiếm được ưu tiên trước).
    - Với mọi lớp có >= 3 ảnh gốc, bảo đảm phủ tối thiểu 1 ảnh cho mỗi tập Train, Val, Test.
    - Sau khi đã đủ độ phủ tối thiểu, phân bổ ảnh vào tập có độ thiếu hụt tương đối
      `(desired - assigned) / ratio` lớn nhất để giữ sát tỷ lệ 70/15/15 trên từng lớp.

    Trả về:
        dict ánh xạ `{image_key: "train" | "val" | "test"}`.
    """
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6, "Tổng tỷ lệ phải bằng 1.0"
    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    splits = ("train", "val", "test")

    rng = np.random.default_rng(seed)

    # Thống kê tổng instance và tổng ảnh gốc cho từng lớp
    total_inst_per_class: Counter[int] = Counter()
    total_imgs_per_class: Counter[int] = Counter()
    total_all_inst = 0
    for img_key, cls_counter in image_to_classes.items():
        for cid, cnt in cls_counter.items():
            total_inst_per_class[cid] += cnt
            total_imgs_per_class[cid] += 1
            total_all_inst += cnt

    desired_inst = {
        cid: {s: total_inst_per_class[cid] * ratios[s] for s in splits}
        for cid in total_inst_per_class
    }
    assigned_inst: dict[int, dict[str, int]] = {
        cid: {s: 0 for s in splits} for cid in total_inst_per_class
    }
    desired_total = {s: total_all_inst * ratios[s] for s in splits}
    assigned_total = {s: 0 for s in splits}

    # Xáo trộn danh sách ảnh với seed cố định để chọn ngẫu nhiên có tái lập
    all_images = sorted(image_to_classes.keys())
    perm = rng.permutation(len(all_images))
    shuffled_images = [all_images[int(i)] for i in perm]
    unassigned: set[str] = set(shuffled_images)

    # Chỉ mục ngược: class_id -> danh sách ảnh (theo thứ tự đã xáo trộn)
    class_to_imgs: dict[int, list[str]] = defaultdict(list)
    for img_key in shuffled_images:
        for cid in image_to_classes[img_key]:
            class_to_imgs[cid].append(img_key)

    assignment: dict[str, str] = {}

    def assign_image(img_key: str, split_name: str) -> None:
        assignment[img_key] = split_name
        unassigned.remove(img_key)
        for cid, cnt in image_to_classes[img_key].items():
            assigned_inst[cid][split_name] += cnt
            assigned_total[split_name] += cnt

    while unassigned:
        # Tìm lớp còn ảnh chưa gán có ít ảnh chưa gán nhất (ưu tiên lớp hiếm)
        candidate_classes = []
        for cid, imgs in class_to_imgs.items():
            rem = [im for im in imgs if im in unassigned]
            if rem:
                candidate_classes.append((len(rem), total_inst_per_class[cid], cid, rem))

        if not candidate_classes:
            break

        candidate_classes.sort(key=lambda x: (x[0], x[1], x[2]))
        _, _, rarest_cid, rem_imgs = candidate_classes[0]

        for img_key in rem_imgs:
            if img_key not in unassigned:
                continue

            # Bước đảm bảo độ phủ: nếu lớp có >= 3 ảnh gốc, ưu tiên lấp đủ mỗi tập >= 1 mẫu trước
            if total_imgs_per_class[rarest_cid] >= 3:
                if assigned_inst[rarest_cid]["train"] == 0:
                    chosen_split = "train"
                elif assigned_inst[rarest_cid]["val"] == 0:
                    chosen_split = "val"
                elif assigned_inst[rarest_cid]["test"] == 0:
                    chosen_split = "test"
                else:
                    chosen_split = _pick_best_split_by_deficit(
                        rarest_cid, desired_inst, assigned_inst, desired_total, assigned_total, ratios
                    )
            else:
                chosen_split = _pick_best_split_by_deficit(
                    rarest_cid, desired_inst, assigned_inst, desired_total, assigned_total, ratios
                )

            assign_image(img_key, chosen_split)

    return assignment


def _pick_best_split_by_deficit(
    cid: int,
    desired_inst: dict[int, dict[str, float]],
    assigned_inst: dict[int, dict[str, int]],
    desired_total: dict[str, float],
    assigned_total: dict[str, int],
    ratios: dict[str, float],
) -> str:
    """Chọn tập có độ thiếu hụt tương đối lớn nhất cho lớp `cid` (ưu tiên train khi hòa)."""
    splits = ("train", "val", "test")
    best_split = "train"
    best_score = (-1e18, -1e18, -1)
    tie_priority = {"train": 2, "val": 1, "test": 0}

    for s in splits:
        cls_deficit_norm = (desired_inst[cid][s] - assigned_inst[cid][s]) / ratios[s]
        tot_deficit_norm = (desired_total[s] - assigned_total[s]) / ratios[s]
        score = (round(cls_deficit_norm, 6), round(tot_deficit_norm, 6), tie_priority[s])
        if score > best_score:
            best_score = score
            best_split = s
    return best_split


def crop_bbox_with_padding(
    img_bgr: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    padding_ratio: float = 0.12,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """
    Cắt ảnh biển báo từ ảnh toàn cảnh với phần biên nới rộng thêm `padding_ratio` mỗi chiều
    (giữ nguyên viền màu đỏ/xanh/vàng đặc trưng của biển báo, kẹp an toàn trong biên ảnh).
    """
    h, w = img_bgr.shape[:2]
    bw = x2 - x1
    bh = y2 - y1
    pad_x = bw * padding_ratio
    pad_y = bh * padding_ratio

    nx1 = max(0, int(round(x1 - pad_x)))
    ny1 = max(0, int(round(y1 - pad_y)))
    nx2 = min(w, int(round(x2 + pad_x)))
    ny2 = min(h, int(round(y2 + pad_y)))

    nx2 = max(nx1 + 1, nx2)
    ny2 = max(ny1 + 1, ny2)
    return img_bgr[ny1:ny2, nx1:nx2].copy(), (nx1, ny1, nx2, ny2)


def _plot_split_by_group(df_group: pd.DataFrame, save_path: Path) -> None:
    """Hình 3.5: Biểu đồ phân bố số lượng mẫu Train / Val / Test theo 4 nhóm biển QCVN 41:2019."""
    fig, ax = plt.subplots(figsize=(10, 5.2))
    groups = df_group["group_name"].tolist()
    x = np.arange(len(groups))
    width = 0.25

    b1 = ax.bar(x - width, df_group["train_count"], width, label="Train (~70%)", color="#1f77b4")
    b2 = ax.bar(x, df_group["val_count"], width, label="Val (~15%)", color="#ff7f0e")
    b3 = ax.bar(x + width, df_group["test_count"], width, label="Test (~15%)", color="#2ca02c")

    max_h = max(
        1.0,
        float(df_group[["train_count", "val_count", "test_count"]].to_numpy().max()),
    )
    offset = max_h * 0.015
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + offset,
                f"{int(h)}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax.set_ylim(0, max_h * 1.15)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=10)
    ax.set_ylabel("Số lượng biển báo đã crop (instance)", fontsize=10.5)
    ax.set_title(
        "Phân bố tập Train / Val / Test theo 4 nhóm biển QCVN 41:2019/BGTVT (chia theo ảnh gốc)",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend()
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _export_demo_samples(
    df_meta: pd.DataFrame,
    processed_dir: Path,
    samples_dir: Path,
    num_samples: int = 16,
) -> list[dict[str, Any]]:
    """
    Chọn ~16 ảnh biển báo rõ nét từ tập TEST đại diện đủ 4 nhóm biển QCVN 41:2019
    lưu vào `data/samples/` để bấm thử nhanh khi demo Web App offline.
    """
    if samples_dir.exists():
        shutil.rmtree(samples_dir)
    samples_dir.mkdir(parents=True, exist_ok=True)

    df_test = df_meta[df_meta["split"] == "test"].copy()
    if df_test.empty:
        return []

    df_test["min_crop_side"] = df_test[["crop_w", "crop_h"]].min(axis=1)
    # Ưu tiên những biển báo tiêu biểu, đa dạng nhóm biển và có kích thước rõ nét
    preferred_cids = [2, 7, 10, 32, 38, 39, 41, 46, 0, 5, 13, 27, 3, 9, 8, 12]
    chosen_rows = []
    used_cids: set[int] = set()

    for cid in preferred_cids:
        sub = df_test[df_test["class_id"] == cid].sort_values("min_crop_side", ascending=False)
        if not sub.empty:
            chosen_rows.append(sub.iloc[0])
            used_cids.add(cid)
        if len(chosen_rows) >= num_samples:
            break

    # Bổ sung thêm lớp khác nếu chưa đủ num_samples
    if len(chosen_rows) < num_samples:
        remaining = df_test[~df_test["class_id"].isin(used_cids)].sort_values(
            "min_crop_side", ascending=False
        )
        for _, row in remaining.iterrows():
            cid = int(row["class_id"])
            if cid in used_cids:
                continue
            chosen_rows.append(row)
            used_cids.add(cid)
            if len(chosen_rows) >= num_samples:
                break

    manifest: list[dict[str, Any]] = []
    for idx, row in enumerate(chosen_rows, start=1):
        src = processed_dir / str(row["crop_relpath"])
        dst_name = f"sample_{idx:02d}_id{int(row['class_id']):02d}.png"
        dst = samples_dir / dst_name
        shutil.copy2(src, dst)
        manifest.append(
            {
                "filename": dst_name,
                "class_id": int(row["class_id"]),
                "class_name": str(row["class_name"]),
                "group_name": str(row["group_name"]),
                "source_image": str(row["source_image"]),
                "crop_size": [int(row["crop_w"]), int(row["crop_h"])],
            }
        )

    (samples_dir / "samples_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def prepare_dataset(
    raw_dir: str | Path | None = None,
    processed_dir: str | Path | None = None,
    config_path: str | Path = "configs/config.yaml",
    clean_output: bool = True,
) -> dict[str, Any]:
    """
    Chạy trọn vẹn bước chuẩn bị dataset classification từ ảnh toàn cảnh + nhãn YOLO gốc.

    Trả về từ điển `summary` chứa toàn bộ số liệu xác minh không rò rỉ dữ liệu.
    """
    cfg = load_config(config_path)
    seed = int(cfg["project"].get("seed", 42))
    set_global_seed(seed)

    raw_path = resolve_path(raw_dir if raw_dir is not None else cfg["paths"]["raw_dir"])
    out_path = resolve_path(
        processed_dir if processed_dir is not None else cfg["paths"]["processed_dir"]
    )
    tables_dir = resolve_path(cfg["paths"]["tables_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    samples_dir = resolve_path(cfg["paths"].get("sample_images_dir", "data/samples"))
    classes_map = load_classes(cfg["paths"]["classes_file"])

    ds_cfg = cfg["dataset"]
    pad_ratio = float(ds_cfg.get("bbox_padding_ratio", 0.12))
    train_ratio = float(ds_cfg.get("train_ratio", 0.70))
    val_ratio = float(ds_cfg.get("val_ratio", 0.15))
    test_ratio = float(ds_cfg.get("test_ratio", 0.15))
    min_bbox_px = float(ds_cfg.get("min_bbox_size_px", 8))
    drop_class_ids = set(int(x) for x in ds_cfg.get("drop_class_ids", []))
    merge_class_map = {int(k): int(v) for k, v in ds_cfg.get("merge_class_map", {}).items()}

    # 1. Quét toàn bộ cặp ảnh - nhãn gốc (KHÔNG sửa hay xóa data/raw)
    images, pairs, _ = discover_image_label_pairs(raw_path)

    valid_image_records: dict[str, dict[str, Any]] = {}
    image_to_classes: dict[str, Counter[int]] = {}
    filtered_too_small = 0
    filtered_dropped_cls = 0
    skipped_empty_images = 0
    total_raw_boxes = 0

    for img_path in images:
        label_path = pairs[img_path]
        if label_path is None:
            skipped_empty_images += 1
            continue

        # Đọc kích thước nhanh để giải mã bbox YOLO
        img_bgr = read_image_bgr(img_path)
        img_h, img_w = img_bgr.shape[:2]
        anns, _, _ = parse_yolo_label_file(label_path, img_w=img_w, img_h=img_h)
        if not anns:
            skipped_empty_images += 1
            continue

        kept_anns = []
        cls_counter: Counter[int] = Counter()
        for ann in anns:
            total_raw_boxes += 1
            cid = merge_class_map.get(ann["class_id"], ann["class_id"])
            if cid in drop_class_ids:
                filtered_dropped_cls += 1
                continue
            if min(ann["bbox_w"], ann["bbox_h"]) < min_bbox_px:
                filtered_too_small += 1
                continue
            ann_copy = dict(ann)
            ann_copy["class_id"] = cid
            kept_anns.append(ann_copy)
            cls_counter[cid] += 1

        if not kept_anns:
            skipped_empty_images += 1
            continue

        img_key = img_path.relative_to(raw_path).as_posix()
        valid_image_records[img_key] = {
            "img_path": img_path,
            "img_w": img_w,
            "img_h": img_h,
            "anns": kept_anns,
        }
        image_to_classes[img_key] = cls_counter

    # 2. Chia train/val/test = 70/15/15 theo ẢNH GỐC (Iterative Multi-Label Stratification)
    image_split_map = iterative_stratified_image_split(
        image_to_classes=image_to_classes,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    # Xác minh cứng không rò rỉ dữ liệu ở mức ảnh gốc
    split_image_lists: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for img_key, sp in sorted(image_split_map.items()):
        split_image_lists[sp].append(img_key)

    train_set = set(split_image_lists["train"])
    val_set = set(split_image_lists["val"])
    test_set = set(split_image_lists["test"])
    assert len(train_set & val_set) == 0, "Rò rỉ dữ liệu giữa train và val!"
    assert len(train_set & test_set) == 0, "Rò rỉ dữ liệu giữa train và test!"
    assert len(val_set & test_set) == 0, "Rò rỉ dữ liệu giữa val và test!"

    # 3. Chuẩn bị thư mục đầu ra `data/processed/<split>/<class_id:02d>/`
    if clean_output and out_path.exists():
        for sub in ("train", "val", "test"):
            sub_dir = out_path / sub
            if sub_dir.exists():
                shutil.rmtree(sub_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 4. Crop và lưu ảnh PNG không nén + tạo metadata.csv
    metadata_rows: list[dict[str, Any]] = []
    all_instances_for_grid: list[dict[str, Any]] = []
    split_class_counts: dict[str, Counter[int]] = {
        "train": Counter(),
        "val": Counter(),
        "test": Counter(),
    }

    for img_key in sorted(valid_image_records.keys()):
        rec = valid_image_records[img_key]
        split_name = image_split_map[img_key]
        img_path: Path = rec["img_path"]
        img_bgr = read_image_bgr(img_path)

        for box_idx, ann in enumerate(rec["anns"]):
            cid = int(ann["class_id"])
            crop_bgr, (nx1, ny1, nx2, ny2) = crop_bbox_with_padding(
                img_bgr,
                x1=ann["x1"],
                y1=ann["y1"],
                x2=ann["x2"],
                y2=ann["y2"],
                padding_ratio=pad_ratio,
            )

            cls_folder = f"{cid:02d}"
            filename = f"{img_path.stem}_b{box_idx:02d}.png"
            rel_path = f"{split_name}/{cls_folder}/{filename}"
            save_file = out_path / rel_path
            write_image_bgr(save_file, crop_bgr)

            cls_info = classes_map.get(cid, {})
            cname = str(cls_info.get("name", f"Class_{cid}"))
            gname = str(cls_info.get("group", "Khác"))

            split_class_counts[split_name][cid] += 1
            metadata_rows.append(
                {
                    "split": split_name,
                    "class_id": cid,
                    "class_name": cname,
                    "group_name": gname,
                    "crop_relpath": rel_path,
                    "source_image": img_key,
                    "bbox_idx": box_idx,
                    "orig_w": rec["img_w"],
                    "orig_h": rec["img_h"],
                    "bbox_w": round(ann["bbox_w"], 1),
                    "bbox_h": round(ann["bbox_h"], 1),
                    "crop_w": nx2 - nx1,
                    "crop_h": ny2 - ny1,
                }
            )
            all_instances_for_grid.append(
                {
                    "image_path": str(img_path),
                    **ann,
                }
            )

    # Lưu metadata.csv và split_images.json
    df_meta = pd.DataFrame(metadata_rows)
    df_meta.to_csv(out_path / "metadata.csv", index=False, encoding="utf-8-sig")
    (out_path / "split_images.json").write_text(
        json.dumps(split_image_lists, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 5. Tạo bảng thống kê cho Chương 3 báo cáo
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    present_cids = sorted(set(df_meta["class_id"].tolist()))
    split_rows = []
    missing_in_any_split = []
    for cid in present_cids:
        tr = int(split_class_counts["train"][cid])
        va = int(split_class_counts["val"][cid])
        te = int(split_class_counts["test"][cid])
        tot = tr + va + te
        if tr == 0 or va == 0 or te == 0:
            missing_in_any_split.append({"class_id": cid, "train": tr, "val": va, "test": te})
        cls_info = classes_map.get(cid, {})
        split_rows.append(
            {
                "class_id": cid,
                "class_name": cls_info.get("name", f"Class_{cid}"),
                "group_name": cls_info.get("group", "Khác"),
                "qcvn_code": cls_info.get("qcvn_code", ""),
                "train_count": tr,
                "val_count": va,
                "test_count": te,
                "total_count": tot,
                "train_pct": round(100.0 * tr / max(1, tot), 1),
                "val_pct": round(100.0 * va / max(1, tot), 1),
                "test_pct": round(100.0 * te / max(1, tot), 1),
            }
        )

    df_split_cls = pd.DataFrame(split_rows)
    df_split_cls.to_csv(tables_dir / "table_3_1_split_by_class.csv", index=False, encoding="utf-8-sig")

    # Bảng 3.2: Tổng hợp theo 4 nhóm biển QCVN 41:2019
    group_order = ["Biển báo cấm", "Biển báo nguy hiểm", "Biển hiệu lệnh", "Biển chỉ dẫn"]
    group_rows = []
    total_cropped = len(df_meta)
    for g in group_order:
        sub = df_split_cls[df_split_cls["group_name"] == g]
        if sub.empty:
            continue
        tot_g = int(sub["total_count"].sum())
        group_rows.append(
            {
                "group_name": g,
                "num_classes": int(len(sub)),
                "train_count": int(sub["train_count"].sum()),
                "val_count": int(sub["val_count"].sum()),
                "test_count": int(sub["test_count"].sum()),
                "total_count": tot_g,
                "ratio_pct": round(100.0 * tot_g / max(1, total_cropped), 2),
            }
        )
    df_group = pd.DataFrame(group_rows)
    df_group.to_csv(
        tables_dir / "table_3_2_group_distribution.csv", index=False, encoding="utf-8-sig"
    )

    # 6. Vẽ biểu đồ Chương 3 (xuất lại fig_3_4 đã sửa lỗi đè chữ + vẽ thêm fig_3_5)
    class_name_simple = {cid: str(info.get("name", f"Class_{cid}")) for cid, info in classes_map.items()}
    if all_instances_for_grid:
        _plot_cropped_samples_grid(
            all_instances_for_grid,
            class_map=class_name_simple,
            save_path=figures_dir / "fig_3_4_cropped_samples_grid.png",
            padding_ratio=pad_ratio,
        )
    if not df_group.empty:
        _plot_split_by_group(df_group, save_path=figures_dir / "fig_3_5_split_by_group.png")

    # 7. Xuất bộ ảnh mẫu offline cho Demo Web App (GĐ 7)
    demo_samples = _export_demo_samples(
        df_meta=df_meta,
        processed_dir=out_path,
        samples_dir=samples_dir,
        num_samples=16,
    )

    train_crops = int(sum(split_class_counts["train"].values()))
    val_crops = int(sum(split_class_counts["val"].values()))
    test_crops = int(sum(split_class_counts["test"].values()))

    summary: dict[str, Any] = {
        "seed": seed,
        "bbox_padding_ratio": pad_ratio,
        "min_bbox_size_px": min_bbox_px,
        "num_classes": len(present_cids),
        "total_raw_images_scanned": len(images),
        "skipped_empty_or_unlabeled_images": skipped_empty_images,
        "valid_original_images": len(valid_image_records),
        "total_raw_boxes": total_raw_boxes,
        "filtered_too_small_boxes": filtered_too_small,
        "filtered_dropped_class_boxes": filtered_dropped_cls,
        "total_cropped_images": total_cropped,
        "original_images_per_split": {
            "train": len(split_image_lists["train"]),
            "val": len(split_image_lists["val"]),
            "test": len(split_image_lists["test"]),
        },
        "cropped_instances_per_split": {
            "train": train_crops,
            "val": val_crops,
            "test": test_crops,
            "train_pct": round(100.0 * train_crops / max(1, total_cropped), 2),
            "val_pct": round(100.0 * val_crops / max(1, total_cropped), 2),
            "test_pct": round(100.0 * test_crops / max(1, total_cropped), 2),
        },
        "zero_image_leakage_verified": True,
        "classes_in_train": len([c for c, n in split_class_counts["train"].items() if n > 0]),
        "classes_in_val": len([c for c, n in split_class_counts["val"].items() if n > 0]),
        "classes_in_test": len([c for c, n in split_class_counts["test"].items() if n > 0]),
        "missing_in_any_split": missing_in_any_split,
        "rare_classes_split_check": [
            r for r in split_rows if r["total_count"] < int(ds_cfg.get("min_samples_threshold", 15))
        ],
        "group_distribution": group_rows,
        "demo_samples_exported": len(demo_samples),
    }

    (tables_dir / "prepare_dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def print_prepare_summary(summary: dict[str, Any]) -> None:
    """In tóm tắt quá trình crop và chia tập để kiểm tra nhanh trên Colab."""
    print("=" * 72)
    print("KẾT QUẢ CHUẨN BỊ DATASET CLASSIFICATION (CROP + CHIA THEO ẢNH GỐC)")
    print("=" * 72)
    print(f"  - Seed cố định                  : {summary['seed']}")
    print(f"  - Nới rộng bbox mỗi chiều       : +{int(summary['bbox_padding_ratio'] * 100)}%")
    print(f"  - Ngưỡng lọc bbox quá nhỏ       : < {summary['min_bbox_size_px']} px")
    print(f"  - Tổng ảnh gốc hợp lệ           : {summary['valid_original_images']} "
          f"(bỏ qua {summary['skipped_empty_or_unlabeled_images']} ảnh rỗng)")
    print(f"  - Tổng bbox gốc / lọc nhỏ / giữ : {summary['total_raw_boxes']} / "
          f"{summary['filtered_too_small_boxes']} / {summary['total_cropped_images']}")
    print(f"  - Xác minh 0 ảnh trùng giữa tập : {summary['zero_image_leakage_verified']}")

    orig_sp = summary["original_images_per_split"]
    crop_sp = summary["cropped_instances_per_split"]
    print("\n  Phân bổ theo ẢNH GỐC:")
    print(f"    Train: {orig_sp['train']} ảnh | Val: {orig_sp['val']} ảnh | Test: {orig_sp['test']} ảnh")
    print("  Phân bổ theo ẢNH BIỂN ĐÃ CROP:")
    print(
        f"    Train: {crop_sp['train']} ({crop_sp['train_pct']}%) | "
        f"Val: {crop_sp['val']} ({crop_sp['val_pct']}%) | "
        f"Test: {crop_sp['test']} ({crop_sp['test_pct']}%)"
    )
    print(
        f"  - Độ phủ lớp (Train/Val/Test)   : "
        f"{summary['classes_in_train']}/{summary['classes_in_val']}/{summary['classes_in_test']} "
        f"trên tổng {summary['num_classes']} lớp"
    )
    if summary["rare_classes_split_check"]:
        print("\n  Kiểm tra phân bổ 3 lớp hiếm (< 15 mẫu):")
        for rc in summary["rare_classes_split_check"]:
            print(
                f"    [{rc['class_id']:02d}] {rc['class_name']}: "
                f"Train={rc['train_count']}, Val={rc['val_count']}, Test={rc['test_count']}"
            )
    print("\n  Phân bố theo 4 nhóm biển QCVN 41:2019:")
    for g in summary["group_distribution"]:
        print(
            f"    - {g['group_name']} ({g['num_classes']} lớp): "
            f"Train={g['train_count']}, Val={g['val_count']}, Test={g['test_count']} "
            f"(Tổng={g['total_count']}, {g['ratio_pct']}%)"
        )
    print(f"\n  - Đã xuất ảnh mẫu cho Demo      : {summary['demo_samples_exported']} ảnh vào data/samples/")
    print("=" * 72)


if __name__ == "__main__":
    res = prepare_dataset()
    print_prepare_summary(res)
