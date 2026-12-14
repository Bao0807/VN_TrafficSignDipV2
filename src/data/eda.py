"""
Mô-đun khảo sát dữ liệu (EDA) cho bộ dữ liệu Vietnamese Traffic Signs.

Chức năng chính:
- Quét tự động cấu trúc thư mục dữ liệu gốc (`data/raw/`), kể cả khi giải nén có thư mục con.
- Xác minh định dạng nhãn chính xác (YOLO 5 cột, polygon, XML/CSV...), phát hiện ảnh thiếu nhãn/nhãn lỗi.
- Đọc danh sách tên lớp (`classes_vie.txt` / `classes.txt` / `data.yaml`) và kiểm tra số lượng instance từng lớp.
- Thống kê định dạng ảnh (jpg/png), số kênh màu, kích thước ảnh gốc và kích thước bbox (pixel).
- Phân tích mức độ mất cân bằng lớp, liệt kê chi tiết các lớp quá ít mẫu (< ngưỡng trong config).
- Xuất đầy đủ bảng CSV/JSON (`reports/tables/`) và hình minh họa (`reports/figures/`) cho Chương 3 báo cáo.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils import load_config, resolve_path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _inspect_directory_tree(root: Path, max_depth: int = 3) -> list[str]:
    """Liệt kê tóm tắt cấu trúc thư mục gốc (tối đa `max_depth` cấp) để báo cáo EDA."""
    lines: list[str] = []
    if not root.exists():
        return [f"(Không tồn tại: {root})"]

    def walk(curr: Path, depth: int) -> None:
        if depth > max_depth:
            return
        entries = sorted(curr.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        dirs = [p for p in entries if p.is_dir()]
        files = [p for p in entries if p.is_file()]
        indent = "  " * depth
        if depth > 0:
            lines.append(f"{indent}{curr.name}/ ({len(dirs)} thư mục, {len(files)} tệp)")
        else:
            lines.append(f"{curr.name}/ ({len(dirs)} thư mục, {len(files)} tệp)")
        # Liệt kê các tệp nhỏ không phải ảnh (txt, yaml, csv, json...) ở cấp trên
        meta_files = [f for f in files if f.suffix.lower() not in IMAGE_EXTS]
        for mf in meta_files[:15]:
            lines.append(f"{indent}  - {mf.name}")
        if len(meta_files) > 15:
            lines.append(f"{indent}  ... (+{len(meta_files) - 15} tệp khác)")
        for d in dirs:
            walk(d, depth + 1)

    walk(root, 0)
    return lines


def find_class_file(raw_dir: Path) -> Path | None:
    """Tìm tệp danh sách tên lớp (ưu tiên `classes_vie.txt`, sau đó `classes.txt`, `*.names`, `*.yaml`)."""
    candidates_priority = [
        "classes_vie.txt",
        "classes_vi.txt",
        "classes.txt",
        "obj.names",
        "data.yaml",
    ]
    all_files = [p for p in raw_dir.rglob("*") if p.is_file()]
    for name in candidates_priority:
        for f in all_files:
            if f.name.lower() == name:
                return f
    # Tìm dự phòng các file có chữ 'class' trong tên
    for f in all_files:
        if "class" in f.name.lower() and f.suffix.lower() in {".txt", ".json", ".yaml", ".csv"}:
            return f
    return None


def parse_class_names(class_file: Path | None) -> tuple[dict[int, str], list[str]]:
    """
    Đọc danh sách tên lớp từ `classes_vie.txt` (hoặc tương đương).

    Trả về:
        - `class_map`: dict {class_id: tên lớp}
        - `raw_lines_sample`: 15 dòng đầu nguyên bản để xác minh định dạng.
    """
    if class_file is None or not class_file.exists():
        return {}, []

    text = class_file.read_text(encoding="utf-8-sig", errors="replace")
    raw_lines = [line.strip() for line in text.splitlines() if line.strip()]
    sample = raw_lines[:15]

    class_map: dict[int, str] = {}
    if class_file.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        data = yaml.safe_load(text) or {}
        names = data.get("names", {})
        if isinstance(names, list):
            class_map = {idx: str(name) for idx, name in enumerate(names)}
        elif isinstance(names, dict):
            class_map = {int(k): str(v) for k, v in names.items()}
        return class_map, sample

    # Định dạng .txt: có thể là "tên lớp" mỗi dòng (0-indexed) hoặc "id tên lớp" / "id: tên lớp"
    for idx, line in enumerate(raw_lines):
        # Kiểm tra xem có phải dạng "<số nguyên><tab/dấu cách/dấu hai chấm><tên>" không
        parts_tab = line.split("\t", 1)
        if len(parts_tab) == 2 and parts_tab[0].strip().isdigit():
            class_map[int(parts_tab[0].strip())] = parts_tab[1].strip()
            continue
        class_map[idx] = line

    return class_map, sample


def discover_image_label_pairs(raw_dir: Path) -> tuple[list[Path], dict[Path, Path | None], list[Path]]:
    """
    Quét toàn bộ ảnh trong `raw_dir` và ghép cặp với tệp nhãn `.txt` tương ứng.

    Hỗ trợ các bố cục phổ biến:
      - `images/xxx.jpg` <-> `labels/xxx.txt`
      - `images/train/xxx.jpg` <-> `labels/train/xxx.txt`
      - `train/images/xxx.jpg` <-> `train/labels/xxx.txt`
      - `xxx.jpg` <-> `xxx.txt` (cùng thư mục)
    """
    images = sorted(
        [p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    )

    # Lập chỉ mục tất cả file .txt không phải file class/readme
    exclude_names = {"classes_vie.txt", "classes_vi.txt", "classes.txt", "readme.txt", "notes.txt"}
    label_files = sorted(
        [
            p
            for p in raw_dir.rglob("*.txt")
            if p.is_file() and p.name.lower() not in exclude_names and "class" not in p.name.lower()
        ]
    )

    # Tạo bản đồ tra cứu nhanh theo stem
    labels_by_stem: dict[str, list[Path]] = defaultdict(list)
    for lf in label_files:
        labels_by_stem[lf.stem].append(lf)

    pairs: dict[Path, Path | None] = {}
    used_labels: set[Path] = set()

    for img_path in images:
        matched: Path | None = None

        # Ưu tiên 1: thay thư mục 'images' bằng 'labels' trên đường dẫn tương đối
        parts = list(img_path.parts)
        for i in range(len(parts) - 1, -1, -1):
            if parts[i].lower() == "images":
                candidate_parts = parts.copy()
                candidate_parts[i] = "labels"
                candidate = Path(*candidate_parts).with_suffix(".txt")
                if candidate.exists():
                    matched = candidate
                    break

        # Ưu tiên 2: tệp .txt nằm cùng thư mục ảnh
        if matched is None:
            same_dir_txt = img_path.with_suffix(".txt")
            if same_dir_txt.exists():
                matched = same_dir_txt

        # Ưu tiên 3: trùng tên (stem) duy nhất trong danh sách nhãn
        if matched is None and img_path.stem in labels_by_stem:
            cands = labels_by_stem[img_path.stem]
            if len(cands) == 1:
                matched = cands[0]
            else:
                # Chọn file có cùng tên thư mục cha gần nhất (ví dụ train/val/test)
                parent_name = img_path.parent.name.lower()
                for c in cands:
                    if c.parent.name.lower() == parent_name:
                        matched = c
                        break
                if matched is None:
                    matched = cands[0]

        pairs[img_path] = matched
        if matched is not None:
            used_labels.add(matched)

    orphan_labels = [lf for lf in label_files if lf not in used_labels]
    return images, pairs, orphan_labels


def parse_yolo_label_file(
    label_path: Path,
    img_w: int,
    img_h: int,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """
    Đọc một file nhãn YOLO `.txt`.
    Hỗ trợ cả YOLO bbox chuẩn 5 cột (`cls cx cy w h`) và YOLO polygon (>5 cột, lấy khung bao ngoài).
    """
    annotations: list[dict[str, Any]] = []
    errors: list[str] = []
    raw_lines: list[str] = []

    text = label_path.read_text(encoding="utf-8-sig", errors="replace")
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        raw_lines.append(line)
        tokens = line.split()
        if len(tokens) < 5:
            errors.append(f"{label_path.name}:{line_no} ít hơn 5 cột: '{line}'")
            continue
        try:
            cls_id = int(float(tokens[0]))
            vals = [float(t) for t in tokens[1:]]
        except ValueError:
            errors.append(f"{label_path.name}:{line_no} không parse được số: '{line}'")
            continue

        if len(vals) == 4:
            cx, cy, bw, bh = vals
            # Kiểm tra tọa độ chuẩn hóa [0, 1] hay tọa độ pixel
            is_normalized = max(cx, cy, bw, bh) <= 1.5
            if is_normalized:
                x1 = (cx - bw / 2.0) * img_w
                y1 = (cy - bh / 2.0) * img_h
                x2 = (cx + bw / 2.0) * img_w
                y2 = (cy + bh / 2.0) * img_h
                fmt = "yolo_bbox_norm"
            else:
                # Có thể là pixel (cx, cy, w, h) hoặc (x1, y1, x2, y2)
                x1, y1, x2, y2 = cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0
                fmt = "pixel_4col"
        else:
            # Dạng polygon (x1 y1 x2 y2 ...): chuyển sang bbox bao ngoài
            xs = vals[0::2]
            ys = vals[1::2]
            is_normalized = max(xs + ys) <= 1.5
            if is_normalized:
                x1, x2 = min(xs) * img_w, max(xs) * img_w
                y1, y2 = min(ys) * img_h, max(ys) * img_h
                fmt = "yolo_polygon_norm"
            else:
                x1, x2 = min(xs), max(xs)
                y1, y2 = min(ys), max(ys)
                fmt = "polygon_pixel"

        # Kẹp trong biên ảnh để tính kích thước thực tế
        x1_c = max(0.0, min(x1, float(img_w)))
        y1_c = max(0.0, min(y1, float(img_h)))
        x2_c = max(0.0, min(x2, float(img_w)))
        y2_c = max(0.0, min(y2, float(img_h)))
        box_w = max(0.0, x2_c - x1_c)
        box_h = max(0.0, y2_c - y1_c)

        annotations.append(
            {
                "class_id": cls_id,
                "x1": x1_c,
                "y1": y1_c,
                "x2": x2_c,
                "y2": y2_c,
                "bbox_w": box_w,
                "bbox_h": box_h,
                "bbox_area": box_w * box_h,
                "aspect_ratio": (box_w / box_h) if box_h > 0 else 0.0,
                "format": fmt,
            }
        )
    return annotations, errors, raw_lines


def _read_image_metadata(img_path: Path) -> tuple[int, int, int] | None:
    """Đọc nhanh (width, height, channels) không sửa số kênh gốc."""
    data = np.fromfile(str(img_path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        h, w = img.shape
        c = 1
    else:
        h, w, c = img.shape
    return w, h, c


def _read_image_rgb(img_path: Path) -> np.ndarray | None:
    data = np.fromfile(str(img_path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _describe_series(values: list[float]) -> dict[str, float]:
    """Tính nhanh min/p10/p25/median/mean/p75/p90/max cho một danh sách số."""
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": round(float(np.min(arr)), 2),
        "p10": round(float(np.percentile(arr, 10)), 2),
        "p25": round(float(np.percentile(arr, 25)), 2),
        "median": round(float(np.median(arr)), 2),
        "mean": round(float(np.mean(arr)), 2),
        "p75": round(float(np.percentile(arr, 75)), 2),
        "p90": round(float(np.percentile(arr, 90)), 2),
        "max": round(float(np.max(arr)), 2),
    }


def _plot_class_distribution(df_cls: pd.DataFrame, threshold: int, save_path: Path) -> None:
    """Hình 3.1: Biểu đồ phân bố số lượng biển báo (instance) theo từng lớp."""
    df_sorted = df_cls.sort_values("instance_count", ascending=True)
    n_classes = len(df_sorted)
    fig_h = max(8.0, n_classes * 0.28)
    fig, ax = plt.subplots(figsize=(12, fig_h))

    colors = [
        "#d62728" if c < threshold else "#1f77b4"
        for c in df_sorted["instance_count"]
    ]
    labels = [
        f"[{int(r.class_id):02d}] {str(r.class_name)[:42]}"
        for r in df_sorted.itertuples()
    ]
    bars = ax.barh(labels, df_sorted["instance_count"], color=colors, edgecolor="none")
    ax.axvline(
        threshold,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label=f"Ngưỡng ít mẫu ({threshold} mẫu)",
    )
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 2, bar.get_y() + bar.get_height() / 2, f"{int(w)}", va="center", fontsize=8)

    ax.set_xlabel("Số lượng biển báo (instance)", fontsize=11)
    ax.set_title("Phân bố số lượng biển báo theo từng lớp (Vietnamese Traffic Signs)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_image_and_bbox_sizes(
    img_ws: list[int],
    img_hs: list[int],
    bbox_ws: list[float],
    bbox_hs: list[float],
    save_path: Path,
) -> None:
    """Hình 3.2: Biểu đồ phân bố kích thước ảnh gốc và kích thước bounding box."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    axes[0].scatter(img_ws, img_hs, alpha=0.35, s=14, color="#2ca02c")
    axes[0].set_title("Kích thước ảnh gốc (W × H)")
    axes[0].set_xlabel("Chiều rộng ảnh (px)")
    axes[0].set_ylabel("Chiều cao ảnh (px)")
    axes[0].grid(True, linestyle=":", alpha=0.5)

    axes[1].hist(bbox_ws, bins=40, alpha=0.65, label="Chiều rộng bbox", color="#1f77b4")
    axes[1].hist(bbox_hs, bins=40, alpha=0.65, label="Chiều cao bbox", color="#ff7f0e")
    axes[1].axvline(64, color="black", linestyle="--", linewidth=1.1, label="64 px (M1)")
    axes[1].axvline(128, color="purple", linestyle="--", linewidth=1.1, label="128 px")
    axes[1].axvline(224, color="red", linestyle="--", linewidth=1.1, label="224 px")
    axes[1].set_title("Phân bố kích thước bbox (pixel)")
    axes[1].set_xlabel("Kích thước cạnh (px)")
    axes[1].set_ylabel("Số lượng bbox")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, linestyle=":", alpha=0.5)

    bbox_min_side = [min(w, h) for w, h in zip(bbox_ws, bbox_hs)]
    axes[2].hist(bbox_min_side, bins=40, color="#9467bd", alpha=0.8)
    axes[2].set_title("Phân bố cạnh nhỏ nhất của bbox")
    axes[2].set_xlabel("min(w, h) (px)")
    axes[2].set_ylabel("Số lượng bbox")
    axes[2].grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_full_images_with_bboxes(
    image_ann_map: dict[Path, list[dict[str, Any]]],
    class_map: dict[int, str],
    save_path: Path,
    num_samples: int = 6,
    seed: int = 42,
) -> None:
    """Hình 3.3: Ví dụ ảnh toàn cảnh đường phố có vẽ bbox gốc."""
    candidates = [p for p, anns in image_ann_map.items() if len(anns) >= 1]
    if not candidates:
        return
    # Ưu tiên chọn các ảnh có nhiều biển báo để minh họa trực quan
    rng = np.random.default_rng(seed)
    multi = [p for p in candidates if len(image_ann_map[p]) >= 2]
    pool = multi if len(multi) >= num_samples else candidates
    selected_idx = rng.choice(len(pool), size=min(num_samples, len(pool)), replace=False)
    selected = [pool[int(i)] for i in selected_idx]

    cols = 3
    rows = int(np.ceil(len(selected) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15, 4.5 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax in axes_flat:
        ax.axis("off")

    for ax, img_path in zip(axes_flat, selected):
        img_rgb = _read_image_rgb(img_path)
        if img_rgb is None:
            continue
        vis = img_rgb.copy()
        anns = image_ann_map[img_path]
        thickness = max(2, int(min(vis.shape[:2]) / 250))
        for ann in anns:
            x1, y1, x2, y2 = int(ann["x1"]), int(ann["y1"]), int(ann["x2"]), int(ann["y2"])
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 40, 40), thickness)
            label_tag = f"ID:{ann['class_id']}"
            cv2.putText(
                vis,
                label_tag,
                (x1, max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(0.5, thickness * 0.25),
                (255, 255, 0),
                max(1, thickness - 1),
                cv2.LINE_AA,
            )
        ax.imshow(vis)
        ax.set_title(f"{img_path.name} ({len(anns)} biển)", fontsize=10)

    fig.suptitle("Ví dụ ảnh toàn cảnh đường phố kèm Bounding Box gốc", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_cropped_samples_grid(
    all_instances: list[dict[str, Any]],
    class_map: dict[int, str],
    save_path: Path,
    padding_ratio: float = 0.12,
) -> None:
    """Hình 3.4: Lưới ảnh mẫu đã crop (1 ảnh đại diện rõ nét nhất cho mỗi lớp)."""
    best_per_class: dict[int, dict[str, Any]] = {}
    for inst in all_instances:
        cid = inst["class_id"]
        if cid not in best_per_class or inst["bbox_area"] > best_per_class[cid]["bbox_area"]:
            best_per_class[cid] = inst

    sorted_cids = sorted(best_per_class.keys())
    if not sorted_cids:
        return

    cols = 6
    rows = int(np.ceil(len(sorted_cids) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(16, 2.7 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax in axes_flat:
        ax.axis("off")

    for ax, cid in zip(axes_flat, sorted_cids):
        inst = best_per_class[cid]
        img_rgb = _read_image_rgb(Path(inst["image_path"]))
        if img_rgb is None:
            continue
        h, w = img_rgb.shape[:2]
        pad_x = inst["bbox_w"] * padding_ratio
        pad_y = inst["bbox_h"] * padding_ratio
        x1 = max(0, int(round(inst["x1"] - pad_x)))
        y1 = max(0, int(round(inst["y1"] - pad_y)))
        x2 = min(w, int(round(inst["x2"] + pad_x)))
        y2 = min(h, int(round(inst["y2"] + pad_y)))
        crop = img_rgb[y1:y2, x1:x2]
        ax.imshow(crop)
        cname = class_map.get(cid, f"Lớp {cid}")
        short_name = cname if len(cname) <= 24 else cname[:22] + "…"
        ax.set_title(f"[{cid}] {short_name}", fontsize=8.5)

    fig.suptitle(
        f"Lưới ảnh mẫu đã crop (+{int(padding_ratio * 100)}% biên) đại diện {len(sorted_cids)} lớp",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_eda(
    raw_dir: str | Path | None = None,
    config_path: str | Path = "configs/config.yaml",
) -> dict[str, Any]:
    """
    Chạy trọn vẹn quy trình EDA trên `data/raw/`, lưu toàn bộ bảng và biểu đồ
    vào `reports/tables/` và `reports/figures/`, trả về từ điển `summary`.
    """
    cfg = load_config(config_path)
    raw_path = resolve_path(raw_dir if raw_dir is not None else cfg["paths"]["raw_dir"])
    tables_dir = resolve_path(cfg["paths"]["tables_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    min_threshold = int(cfg["dataset"].get("min_samples_threshold", 15))
    pad_ratio = float(cfg["dataset"].get("bbox_padding_ratio", 0.12))
    seed = int(cfg["project"].get("seed", 42))

    # 1. Quét cấu trúc thư mục, thống kê toàn bộ phần mở rộng tệp và file tên lớp
    dir_tree = _inspect_directory_tree(raw_path, max_depth=3)
    all_ext_counter = Counter(p.suffix.lower() for p in raw_path.rglob("*") if p.is_file())
    class_file = find_class_file(raw_path)
    class_map, class_raw_sample = parse_class_names(class_file)

    # 2. Quét ảnh và ghép cặp file nhãn
    images, pairs, orphan_labels = discover_image_label_pairs(raw_path)

    ext_counter: Counter[str] = Counter()
    channel_counter: Counter[int] = Counter()
    resolution_counter: Counter[str] = Counter()
    format_counter: Counter[str] = Counter()
    signs_per_image_counter: Counter[int] = Counter()

    img_ws: list[int] = []
    img_hs: list[int] = []
    bbox_ws: list[float] = []
    bbox_hs: list[float] = []
    bbox_min_sides: list[float] = []
    bbox_areas: list[float] = []

    corrupted_images: list[str] = []
    images_without_label: list[str] = []
    empty_label_files: list[str] = []
    parse_errors: list[str] = []
    sample_label_lines: list[str] = []

    class_instance_counts: Counter[int] = Counter()
    class_image_sets: dict[int, set[str]] = defaultdict(set)
    class_bbox_ws: dict[int, list[float]] = defaultdict(list)
    class_bbox_hs: dict[int, list[float]] = defaultdict(list)

    image_ann_map: dict[Path, list[dict[str, Any]]] = {}
    all_instances: list[dict[str, Any]] = []

    for img_path in images:
        ext_counter[img_path.suffix.lower()] += 1
        meta = _read_image_metadata(img_path)
        if meta is None:
            corrupted_images.append(str(img_path.relative_to(raw_path)))
            continue
        w, h, c = meta
        img_ws.append(w)
        img_hs.append(h)
        channel_counter[c] += 1
        resolution_counter[f"{w}x{h}"] += 1

        label_path = pairs[img_path]
        if label_path is None:
            images_without_label.append(str(img_path.relative_to(raw_path)))
            signs_per_image_counter[0] += 1
            continue

        anns, errs, raw_lines = parse_yolo_label_file(label_path, img_w=w, img_h=h)
        if len(sample_label_lines) < 10 and raw_lines:
            for rl in raw_lines[:2]:
                sample_label_lines.append(f"{label_path.name}: {rl}")
        parse_errors.extend(errs)

        if not anns:
            empty_label_files.append(str(label_path.relative_to(raw_path)))
            signs_per_image_counter[0] += 1
            continue

        image_ann_map[img_path] = anns
        signs_per_image_counter[len(anns)] += 1

        for ann in anns:
            cid = ann["class_id"]
            format_counter[ann["format"]] += 1
            class_instance_counts[cid] += 1
            class_image_sets[cid].add(str(img_path))
            class_bbox_ws[cid].append(ann["bbox_w"])
            class_bbox_hs[cid].append(ann["bbox_h"])

            bbox_ws.append(ann["bbox_w"])
            bbox_hs.append(ann["bbox_h"])
            bbox_min_sides.append(min(ann["bbox_w"], ann["bbox_h"]))
            bbox_areas.append(ann["bbox_area"])

            all_instances.append(
                {
                    "image_path": str(img_path),
                    **ann,
                }
            )

    # 3. Tạo bảng thống kê theo từng lớp (bao gồm cả lớp có 0 mẫu trong classes_vie.txt)
    all_class_ids = sorted(set(class_map.keys()) | set(class_instance_counts.keys()))
    rows = []
    for cid in all_class_ids:
        cnt = int(class_instance_counts.get(cid, 0))
        ws_c = class_bbox_ws.get(cid, [])
        hs_c = class_bbox_hs.get(cid, [])
        rows.append(
            {
                "class_id": cid,
                "class_name": class_map.get(cid, f"UNKNOWN_{cid}"),
                "instance_count": cnt,
                "unique_image_count": len(class_image_sets.get(cid, set())),
                "bbox_w_mean": round(float(np.mean(ws_c)), 1) if ws_c else 0.0,
                "bbox_h_mean": round(float(np.mean(hs_c)), 1) if hs_c else 0.0,
                "bbox_min_side_min": round(float(min(min(w, h) for w, h in zip(ws_c, hs_c))), 1)
                if ws_c
                else 0.0,
                "is_rare_lt_threshold": cnt < min_threshold,
            }
        )
    df_cls = pd.DataFrame(rows)
    csv_path = tables_dir / "eda_class_distribution.csv"
    df_cls.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # 4. Phân tích mất cân bằng lớp
    non_zero_counts = [r["instance_count"] for r in rows if r["instance_count"] > 0]
    imbalance_ratio = (
        round(max(non_zero_counts) / min(non_zero_counts), 2) if non_zero_counts else 0.0
    )
    rare_classes = [r for r in rows if r["instance_count"] < min_threshold]
    zero_classes = [r for r in rows if r["instance_count"] == 0]
    unknown_in_labels = [cid for cid in class_instance_counts if cid not in class_map]

    # Thống kê số ảnh có >= 2 biển báo (minh chứng cần chia theo ảnh gốc)
    multi_sign_images = sum(v for k, v in signs_per_image_counter.items() if k >= 2)
    labeled_images = sum(v for k, v in signs_per_image_counter.items() if k >= 1)

    summary: dict[str, Any] = {
        "raw_dir": str(raw_path),
        "directory_tree": dir_tree,
        "all_file_extensions": dict(all_ext_counter),
        "class_file": str(class_file.relative_to(raw_path)) if class_file else None,
        "class_file_sample_lines": class_raw_sample,
        "total_classes_in_file": len(class_map),
        "total_classes_in_labels": len(class_instance_counts),
        "total_classes_union": len(all_class_ids),
        "unknown_class_ids_in_labels": unknown_in_labels,
        "total_images_found": len(images),
        "corrupted_images_count": len(corrupted_images),
        "labeled_images_count": labeled_images,
        "images_without_label_count": len(images_without_label),
        "empty_label_files_count": len(empty_label_files),
        "orphan_label_files_count": len(orphan_labels),
        "parse_errors_count": len(parse_errors),
        "parse_errors_sample": parse_errors[:10],
        "label_formats_detected": dict(format_counter),
        "sample_label_lines": sample_label_lines,
        "total_instances": len(all_instances),
        "multi_sign_images_count": multi_sign_images,
        "multi_sign_images_ratio_pct": round(100.0 * multi_sign_images / max(1, labeled_images), 2),
        "signs_per_image_distribution": {str(k): int(v) for k, v in sorted(signs_per_image_counter.items())},
        "image_extensions": dict(ext_counter),
        "image_channels": {str(k): int(v) for k, v in sorted(channel_counter.items())},
        "top_10_resolutions": dict(resolution_counter.most_common(10)),
        "image_width_stats": _describe_series(img_ws),
        "image_height_stats": _describe_series(img_hs),
        "bbox_width_stats": _describe_series(bbox_ws),
        "bbox_height_stats": _describe_series(bbox_hs),
        "bbox_min_side_stats": _describe_series(bbox_min_sides),
        "bbox_area_stats": _describe_series(bbox_areas),
        "imbalance": {
            "min_samples_threshold": min_threshold,
            "max_class_count": max(non_zero_counts) if non_zero_counts else 0,
            "min_nonzero_class_count": min(non_zero_counts) if non_zero_counts else 0,
            "imbalance_ratio_max_over_min": imbalance_ratio,
            "zero_instance_classes_count": len(zero_classes),
            "rare_classes_lt_threshold_count": len(rare_classes),
            "rare_classes": [
                {
                    "class_id": r["class_id"],
                    "class_name": r["class_name"],
                    "instance_count": r["instance_count"],
                    "unique_image_count": r["unique_image_count"],
                }
                for r in rare_classes
            ],
        },
        "all_classes": [
            {
                "class_id": r["class_id"],
                "class_name": r["class_name"],
                "instance_count": r["instance_count"],
                "unique_image_count": r["unique_image_count"],
            }
            for r in rows
        ],
    }

    summary_path = tables_dir / "eda_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 5. Vẽ và lưu 4 biểu đồ / lưới ảnh cho Chương 3 báo cáo
    if not df_cls.empty:
        _plot_class_distribution(
            df_cls,
            threshold=min_threshold,
            save_path=figures_dir / "fig_3_1_class_distribution.png",
        )
    if img_ws and bbox_ws:
        _plot_image_and_bbox_sizes(
            img_ws,
            img_hs,
            bbox_ws,
            bbox_hs,
            save_path=figures_dir / "fig_3_2_image_bbox_sizes.png",
        )
    if image_ann_map:
        _plot_full_images_with_bboxes(
            image_ann_map,
            class_map=class_map,
            save_path=figures_dir / "fig_3_3_full_images_with_bbox.png",
            num_samples=6,
            seed=seed,
        )
    if all_instances:
        _plot_cropped_samples_grid(
            all_instances,
            class_map=class_map,
            save_path=figures_dir / "fig_3_4_cropped_samples_grid.png",
            padding_ratio=pad_ratio,
        )

    return summary


def print_eda_report(summary: dict[str, Any]) -> None:
    """In báo cáo EDA súc tích, có cấu trúc để người dùng gửi lại ngay sau khi chạy Colab."""
    print("=" * 72)
    print("BÁO CÁO KHẢO SÁT DỮ LIỆU (EDA) — VIETNAMESE TRAFFIC SIGNS")
    print("=" * 72)
    print("\n1. CẤU TRÚC THƯ MỤC DỮ LIỆU GỐC:")
    for line in summary["directory_tree"]:
        print("  ", line)
    print(f"  - Tất cả phần mở rộng tệp: {summary.get('all_file_extensions', {})}")

    print("\n2. TỔNG QUAN ẢNH & NHÃN:")
    print(f"  - File tên lớp phát hiện : {summary['class_file']}")
    print(f"  - 5 dòng đầu file tên lớp: {summary.get('class_file_sample_lines', [])[:5]}")
    print(f"  - Số lớp trong file tên  : {summary['total_classes_in_file']}")
    print(f"  - Số lớp xuất hiện nhãn  : {summary['total_classes_in_labels']}")
    print(f"  - Tổng số ảnh tìm thấy   : {summary['total_images_found']} (lỗi: {summary['corrupted_images_count']})")
    print(f"  - Số ảnh có nhãn hợp lệ  : {summary['labeled_images_count']}")
    print(f"  - Ảnh không có file nhãn : {summary['images_without_label_count']}")
    print(f"  - File nhãn rỗng         : {summary['empty_label_files_count']}")
    print(f"  - File nhãn mồ côi       : {summary['orphan_label_files_count']}")
    print(f"  - Định dạng nhãn         : {summary['label_formats_detected']}")
    print(f"  - Tổng số biển (instance): {summary['total_instances']}")
    print(
        f"  - Ảnh chứa >= 2 biển báo : {summary['multi_sign_images_count']} "
        f"({summary['multi_sign_images_ratio_pct']}%)"
    )
    print(f"  - Định dạng tệp ảnh      : {summary['image_extensions']}")
    print(f"  - Số kênh màu ảnh        : {summary['image_channels']}")

    print("\n3. VÍ DỤ 5 DÒNG NHÃN GỐC:")
    for line in summary["sample_label_lines"][:5]:
        print("  ", line)

    print("\n4. THỐNG KÊ KÍCH THƯỚC ẢNH GỐC & BOUNDING BOX (PIXEL):")
    print(f"  - Chiều rộng ảnh gốc  : {summary['image_width_stats']}")
    print(f"  - Chiều cao ảnh gốc   : {summary['image_height_stats']}")
    print(f"  - Top độ phân giải    : {summary['top_10_resolutions']}")
    print(f"  - Chiều rộng BBox     : {summary['bbox_width_stats']}")
    print(f"  - Chiều cao BBox      : {summary['bbox_height_stats']}")
    print(f"  - Cạnh nhỏ nhất BBox  : {summary['bbox_min_side_stats']}")

    imb = summary["imbalance"]
    print("\n5. MẤT CÂN BẰNG LỚP & CÁC LỚP ÍT MẪU:")
    print(f"  - Lớp nhiều nhất / ít nhất (>0): {imb['max_class_count']} / {imb['min_nonzero_class_count']} "
          f"(tỷ lệ {imb['imbalance_ratio_max_over_min']}x)")
    print(f"  - Số lớp có 0 mẫu              : {imb['zero_instance_classes_count']}")
    print(
        f"  - Số lớp < {imb['min_samples_threshold']} mẫu             : "
        f"{imb['rare_classes_lt_threshold_count']}"
    )
    for rc in imb["rare_classes"]:
        print(
            f"     * [{rc['class_id']:02d}] {rc['class_name']} "
            f"— {rc['instance_count']} biển (trong {rc['unique_image_count']} ảnh)"
        )

    print("\n6. DANH SÁCH ĐẦY ĐỦ TẤT CẢ CÁC LỚP (ID | TÊN | INSTANCE | SỐ ẢNH):")
    for c in summary["all_classes"]:
        print(
            f"  [{c['class_id']:02d}] {c['class_name']} | "
            f"{c['instance_count']} instance | {c['unique_image_count']} ảnh"
        )
    print("=" * 72)


if __name__ == "__main__":
    result = run_eda()
    print_eda_report(result)
