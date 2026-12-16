# VN-Sign AI — Vietnamese Traffic Sign Recognition & Simulated Dashcam

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow%2FKeras-2.16%2B-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20%2B%20MJPEG-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![QCVN 41:2019](https://img.shields.io/badge/QCVN%2041%3A2019-52%20Classes-1E40AF)](#-kết-quả-thực-nghiệm)
[![Tests](https://img.shields.io/badge/pytest-43%20passed-16A34A)](#-kiểm-thử-tự-động)

Hệ thống nhận dạng **52 loại biển báo giao thông đường bộ Việt Nam** theo Quy chuẩn **QCVN 41:2019/BGTVT** (4 nhóm: *Cấm, Nguy hiểm, Hiệu lệnh, Chỉ dẫn*), tích hợp đầy đủ từ tiền xử lý ảnh, đối chiếu phương pháp truyền thống (**HOG + SVM**) với học sâu (**ResNet50**, **MobileNetV2** — 100% mô hình chuẩn từ thư viện chính thức), đánh giá **Robustness / Ablation / Grad-CAM**, đến phần **định vị biển báo đường phố bằng `YOLOv8n` (1 lớp `traffic_sign`, chạy ONNX nhẹ trên OpenCV DNN)** và **Web App FastAPI + Camera hành trình giả lập** chạy **100% OFFLINE trên CPU**.

---

## Mục lục

- [Tính năng nổi bật](#-tính-năng-nổi-bật)
- [Kiến trúc hệ thống](#-kiến-trúc-hệ-thống)
- [Kết quả thực nghiệm](#-kết-quả-thực-nghiệm)
- [Cài đặt & Chạy nhanh (Offline CPU)](#-cài-đặt--chạy-nhanh-offline-cpu)
- [Danh sách REST API](#-danh-sách-rest-api)
- [Huấn luyện lại trên Google Colab (GPU T4)](#-huấn-luyện-lại-trên-google-colab-gpu-t4)
- [Kiến trúc mở — Thêm Localizer / Classifier trong 3 bước](#-kiến-trúc-mở--thêm-localizer--classifier-trong-3-bước)
- [Cấu trúc thư mục](#-cấu-trúc-thư-mục)
- [Kiểm thử tự động](#-kiểm-thử-tự-động)
- [Tài liệu tham khảo (IEEE)](#-tài-liệu-tham-khảo-ieee)

---

## Tính năng nổi bật

- **Độ chính xác cao & chạy thời gian thực trên CPU:** **M3 MobileNetV2 (Fine-tune 2 giai đoạn)** đạt **98,65% Test Accuracy** (99,84% độ chính xác 4 nhóm QCVN 41) với độ trễ chỉ **15,2 ms/ảnh (~65,9 FPS)** trên CPU laptop Windows (`22,63 MB`).
- **Quy trình dữ liệu không rò rỉ (Zero Data Leakage):** Bộ dữ liệu Kaggle *Vietnamese Traffic Signs* (3.216 ảnh đường phố / 8.334 nhãn → 8.293 biển cắt hợp lệ) được chia Train/Val/Test = 70/15/15 **theo ảnh gốc** (`Iterative Multi-Label Stratification`, `seed = 42`), phủ đủ **52/52 lớp** ở cả 3 tập; **cấm tuyệt đối horizontal flip** để không đảo ngược biển rẽ trái/phải.
- **Giải thích mô hình & trực quan hóa đầy đủ:** Hiển thị 5 bước tiền xử lý trung gian (`Ảnh gốc → Bilateral → CLAHE (LAB-L) → Resize → Chuẩn hóa`), bản đồ nhiệt **Grad-CAM** (tính trên pre-softmax logits chống bão hòa), đánh giá **5 điều kiện Robustness** và **Ablation Study**.
- **2 chế độ nhận dạng + Camera hành trình giả lập (3 nguồn):**
  - **Biển đã cắt (`FullImageLocalizer`):** kéo thả ảnh, chụp Webcam hoặc thử nhanh **đủ 52/52 loại biển mẫu** kèm lọc theo 4 nhóm & tìm kiếm không dấu.
  - **Ảnh đường phố (`YoloLocalizer`):** dùng **`YOLOv8n` (1 lớp `traffic_sign`, chạy tệp `.onnx` qua OpenCV DNN — không cần cài PyTorch)** cắt chính xác từng khung biển báo + nới biên `+12%`, sau đó chuyển vào M1/M2/M3 phân loại 52 lớp và vẽ nhãn tiếng Việt có dấu (Pillow).
  - **Camera giả lập:** chạy trên **chuỗi 40 khung đường phố tập Test** (đối chiếu khung GT & tính Mean IoU trực tiếp), **tải Video `.mp4/.avi/.mov`** (stream MJPEG) hoặc **Webcam trực tiếp**, tích hợp **`TemporalTracker` (IoU ≥ 0,30, ≥ 2 khung)** chống báo giả nhấp nháy.
- **Web App tách bạch chuẩn Production:** Backend **FastAPI** + Frontend **HTML/CSS/JS thuần 100% Offline** (tích hợp trợ giúp ngữ cảnh `?` & Swagger API `/docs`).

---

## Kiến trúc hệ thống

Toàn bộ luồng suy luận (ảnh tĩnh, ảnh đường phố, video, webcam) đi qua **đầu mối duy nhất** [`TrafficSignPipeline.process_frame()`](src/pipeline.py), tách biệt rõ tầng định vị (`BaseLocalizer`), tiền xử lý (`src/preprocessing.py`) và phân loại (`BaseClassifier`):

```mermaid
flowchart LR
    A["Đầu vào BGR<br/>(Upload / 52 mẫu / Video / Webcam)"] --> B{"BaseLocalizer"}
    B -->|"Biển đã cắt"| B1["FullImageLocalizer"]
    B -->|"Ảnh đường phố / Camera"| B2["YoloLocalizer<br/>(YOLOv8n ONNX 1 lớp + NMS + pad 12%)"]
    B1 --> C["Preprocessor<br/>Bilateral → CLAHE (LAB-L) → Resize → Normalize"]
    B2 --> C
    C --> D{"BaseClassifier"}
    D --> D1["M1: HOG + SVM<br/>(64×64 • 145.5 FPS)"]
    D --> D2["M2: ResNet50 2GĐ<br/>(224×224 • 19.0 FPS)"]
    D --> D3["M3: MobileNetV2 2GĐ<br/>(224×224 • 65.9 FPS)"]
    D1 & D2 & D3 --> E["Ngưỡng tin cậy + TemporalTracker (Video/Cam)<br/>→ FastAPI Web App / MJPEG Stream"]
```

---

## Kết quả thực nghiệm

### 1. So sánh 3 mô hình phân loại trên tập Test độc lập (1.258 biển báo / 52 lớp)

| Mã | Mô hình | Nguồn thư viện chuẩn | Test Acc | Acc 4 nhóm | F1-Macro | F1-Weighted | Tham số / SVs | Dung lượng | CPU Windows | FPS CPU |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **M1** | **HOG + SVM** | `skimage.feature.hog` + `sklearn.svm.SVC` | 95,31% | 99,28% | 90,62% | 95,17% | 5.491 SVs | 42,91 MB | **6,9 ms** | **145,47** |
| **M2** | **ResNet50 (2GĐ)** | `tf.keras.applications.ResNet50` | 98,57% | **99,84%** | **96,79%** | 98,53% | 23,69M | 201,92 MB | 52,5 ms | 19,03 |
| **M3** | **MobileNetV2 (2GĐ)** | `tf.keras.applications.MobileNetV2` | **98,65%** | **99,84%** | 96,54% | **98,61%** | **2,32M** | **22,63 MB** | 15,2 ms | **65,93** |

### 2. Nghiên cứu triệt tiêu (Ablation) & Cải tiến so với bản gốc

| Cấu hình thí nghiệm (tập Test) | Test Acc | Chênh lệch vs Đầy đủ | F1-Macro | F1-Weighted |
|---|---:|---:|---:|---:|
| **M3 MobileNetV2 — Cải tiến đầy đủ (2GĐ)** | **98,65%** | `0,00%` | 96,54% | **98,61%** |
| M3 MobileNetV2 — Bỏ CLAHE (chỉ Bilateral + Aug + 2GĐ) | 98,97% | `+0,32%` | 99,44% | 98,96% |
| M3 MobileNetV2 — Bỏ Augmentation & Oversampling | 97,30% | `-1,35%` | 92,33% | 97,19% |
| M3 MobileNetV2 — Bỏ Fine-tune GĐ2 (chỉ đóng băng backbone) | 91,97% | **`-6,68%`** | 89,92% | 92,18% |
| M3 MobileNetV2 — Mặc định gốc (Baseline) | 94,59% | **`-4,06%`** | 91,87% | 94,43% |
| **M2 ResNet50 — Cải tiến đầy đủ (2GĐ)** | **98,57%** | `0,00%` | **96,79%** | **98,53%** |
| M2 ResNet50 — Mặc định gốc (Baseline) | 97,85% | `-0,72%` | 93,58% | 97,75% |

### 3. Đánh giá định vị biển báo đường phố (`YoloLocalizer` — 478 ảnh Test gốc, CPU Windows)

| Cấp độ đánh giá (1.263 GT tổng / 770 GT `≥ 28 px`) | Khớp TP | Recall | Precision | F1 | Mean IoU* | Acc phân loại (52 lớp) | CPU (ms/ảnh) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `YoloLocalizer` thuần (`IoU ≥ 0,50`, mọi biển) | 1.167 | **92,40%** | **93,66%** | **93,03%** | 0,652 | — | **25,00 ms** (~40,0 FPS) |
| `YoloLocalizer` thuần (`IoU ≥ 0,50`, biển `≥ 28 px`) | 761 | **98,83%** | 61,08% | 75,50% | 0,652 | — | **25,00 ms** |
| **Đầu cuối `YOLO + MobileNetV2`** (`conf ≥ 65%`, `IoU ≥ 0,50`) | 1.158 | **91,69%** | **94,15%** | **92,90%** | 0,652 | **99,14%** | **75,99 ms** (~13,2 FPS) |

*\*Chú thích: `YoloLocalizer` chủ động nới biên `+12%` mỗi chiều so với khung YOLO gốc để khớp quy trình cắt dữ liệu huấn luyện M1/M2/M3 (về mặt hình học, `IoU` tối đa của hộp nới `+12%` với khung gốc khít là `1 / 1,24² ≈ 0,650`). Nhờ nới biên này, M3 MobileNetV2 đạt **99,14%** độ chính xác phân loại 52 lớp trên 1.158 biển tự cắt ngoài đường phố. Trên chuẩn `model.val(split="test")` của Ultralytics (không nới biên), `YOLOv8n` đạt **mAP@0.50 = 98,06%**, **mAP@50:95 = 77,02%**, Precision **95,73%**, Recall **96,82%**.*

### 4. Minh họa kết quả trực quan

<p align="center">
  <img src="reports/figures/fig_5_6_accuracy_fps_tradeoff.png" alt="Đánh đổi Accuracy - FPS - Dung lượng" width="85%" />
</p>
<p align="center"><em>Hình 5.6: Đánh đổi Accuracy – FPS trên CPU Windows – Dung lượng giữa M1, M2 và M3.</em></p>

<p align="center">
  <img src="reports/figures/fig_5_8_gradcam_comparison.png" alt="Grad-CAM ResNet50 vs MobileNetV2" width="90%" />
</p>
<p align="center"><em>Hình 5.8: Bản đồ nhiệt Grad-CAM chứng minh ResNet50 và MobileNetV2 tập trung đúng vùng ký hiệu biển báo.</em></p>

<p align="center">
  <img src="reports/figures/fig_7_1_yolo_localizer_steps.png" alt="Định vị YOLOv8n + MobileNetV2 trên ảnh đường phố" width="95%" />
</p>
<p align="center"><em>Hình 7.1: Định vị &amp; phân loại đầu cuối <code>YoloLocalizer (YOLOv8n ONNX) + MobileNetV2</code> trên ảnh đường phố tập Test gốc (0 báo giả đèn xe/biển quảng cáo).</em></p>

---

## Cài đặt & Chạy nhanh (Offline CPU)

> **Lưu ý về tệp trọng số & bộ dữ liệu gốc:** Do tệp trọng số mô hình (`.keras`, `.joblib`, riêng ResNet50 ~202 MB) và bộ dữ liệu gốc (`data/raw/` ~757 MB) vượt giới hạn 100 MB của GitHub nên được loại khỏi Git qua [`.gitignore`](.gitignore). Xem hướng dẫn tái huấn luyện bên dưới hoặc tải từ mục **GitHub Releases / Google Drive** của bạn đặt vào `weights/`.

### Bước 1: Clone repo & cài thư viện (Windows PowerShell)

```powershell
git clone <URL_REPO_CUA_BAN>
cd VietnameseTrafficSign

# Tạo và kích hoạt môi trường ảo (Python 3.11 hoặc 3.12)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Cài đặt thư viện chạy Web App & kiểm thử
pip install --upgrade pip
pip install -r requirements-app.txt
```

### Bước 2: Đặt các tệp trọng số cần thiết vào `weights/`

- `weights/mobilenetv2_best.keras` *(22,6 MB — mô hình phân loại mặc định khuyến nghị)*
- `weights/resnet50_best.keras` *(201,9 MB)*
- `weights/hog_svm.joblib` *(42,9 MB)*
- `weights/yolo_sign_localizer.onnx` *(~12 MB — bộ định vị YOLOv8n 1 lớp cho Ảnh đường phố & Camera giả lập)*

### Bước 3: Khởi chạy Web App FastAPI (OFFLINE)

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

- **Giao diện Web App:** http://127.0.0.1:8000
- **Tài liệu REST API tương tác (Swagger UI):** http://127.0.0.1:8000/docs

*(Trên CPU Intel Hybrid Windows, mã nguồn đã tự động đặt `TF_ENABLE_ONEDNN_OPTS=0` kết hợp `tf.function(input_signature=...)` và warm-up ngay khi nạp mô hình để duy trì tốc độ suy luận `15,2 ms/ảnh`.)*

---

## Danh sách REST API

| Phương thức | Đường dẫn | Mô tả |
|---|---|---|
| `GET` | `/api/health` | Kiểm tra trạng thái hệ thống, danh sách mô hình & cấu hình mặc định |
| `GET` | `/api/samples` | Lấy danh sách đủ **52 ảnh mẫu đại diện** (00–51) offline từ tập Test |
| `POST` | `/api/predict` | Nhận dạng 1 ảnh ở chế độ `localizer="full_image"` (5 bước tiền xử lý + Grad-CAM) hoặc `localizer="yolo"` (ảnh đường phố nhiều biển) |
| `POST` | `/api/compare` | Chạy song song cùng 1 ảnh qua cả 3 mô hình M1, M2, M3 |
| `GET` | `/api/camera/sim-frames` | Danh sách 40 khung hình đường phố nối tiếp từ tập Test (kèm GT) |
| `POST` | `/api/camera/frame` | Xử lý 1 khung hình Camera (Giả lập Test / Webcam live) kèm `TemporalTracker` |
| `POST` | `/api/camera/video` | Tải tệp video hành trình (`.mp4/.avi/.mov`, tối đa 80 MB) |
| `GET` | `/api/camera/video/{job_id}/stream` | Luồng **MJPEG** (`multipart/x-mixed-replace`) vẽ khung biển báo & FPS trực tiếp |
| `GET` | `/api/reports` | Lấy toàn bộ bảng CSV & danh mục biểu đồ đánh giá trong `reports/` |

---

## Huấn luyện lại trên Google Colab (GPU T4)

Các notebook trong [`notebooks/`](notebooks/) chỉ gọi hàm dùng chung trong `src/` (không lặp code), tự động tải bộ dữ liệu công khai Kaggle [`maitam/vietnamese-traffic-signs`](https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs) và tự lưu/khôi phục checkpoint trên Google Drive:

1. **EDA & chuẩn bị dữ liệu (có thể chạy trên máy hoặc Colab):** [`01_eda.ipynb`](notebooks/01_eda.ipynb) → [`02_prepare_data.ipynb`](notebooks/02_prepare_data.ipynb)
2. **Huấn luyện M1 (`HOG + SVM`) trên CPU:** [`03_train_hog_svm.ipynb`](notebooks/03_train_hog_svm.ipynb) hoặc `python -m src.training.train_svm`
3. **Huấn luyện M2 (`ResNet50`) & M3 (`MobileNetV2` + Ablation) trên Colab T4 GPU:** [`04_train_resnet50.ipynb`](notebooks/04_train_resnet50.ipynb) → [`05_train_mobilenetv2.ipynb`](notebooks/05_train_mobilenetv2.ipynb)
4. **Huấn luyện bộ định vị `YoloLocalizer` (`YOLOv8n` 1 lớp ONNX, ~5–8 phút T4 GPU):** [`07_train_yolo_localizer.ipynb`](notebooks/07_train_yolo_localizer.ipynb) → tải `yolo_sign_localizer.onnx` về `weights/`
5. **Đánh giá Robustness, Ablation, Grad-CAM & IoU định vị:** [`06_evaluate_robustness_ablation.ipynb`](notebooks/06_evaluate_robustness_ablation.ipynb), sau đó trên Windows CPU chạy:
   ```powershell
   python -m src.evaluation.benchmark_cpu
   python -m src.evaluation.evaluate_localizer
   ```

---

## Kiến trúc mở — Thêm Localizer / Classifier trong 3 bước

Không cần sửa bất kỳ dòng nào trong [`src/preprocessing.py`](src/preprocessing.py) hay các mô hình cũ:

### Ví dụ A: Thêm bộ định vị mới (ví dụ `SsdLocalizer`)
1. Tạo tệp `src/localizers/ssd_localizer.py` kế thừa `BaseLocalizer` và cài hàm `locate(img) -> list[BBox]`.
2. Thêm đúng 2 dòng `elif` trong `create_localizer()` của [`src/pipeline.py`](src/pipeline.py):
   ```python
   elif name == "ssd":
       from src.localizers.ssd_localizer import SsdLocalizer
       return SsdLocalizer(config.get("localizers", {}).get("ssd", {}))
   ```
3. Khai báo tham số dưới `localizers.ssd` trong [`configs/config.yaml`](configs/config.yaml).

### Ví dụ B: Thêm bộ phân loại mới (ví dụ `EfficientNetB0Classifier`)
1. Tạo tệp `src/classifiers/efficientnet.py` kế thừa `BaseClassifier` và cài hàm `predict(img) -> Prediction`.
2. Thêm đúng 2 dòng `elif` trong `create_classifier()` của [`src/pipeline.py`](src/pipeline.py).
3. Khai báo tham số dưới `models.efficientnetb0` trong [`configs/config.yaml`](configs/config.yaml).

---

## Cấu trúc thư mục

```text
VietnameseTrafficSign/
├── configs/
│   ├── config.yaml            # Quản lý tập trung mọi tham số (tiền xử lý, YOLO, camera, mô hình)
│   └── classes.json           # Ánh xạ 52 lớp -> tên tiếng Việt -> mã & 4 nhóm QCVN 41:2019
├── data/
│   ├── raw/                   # 3.216 ảnh đường phố + nhãn YOLO gốc (gitignored; giữ lại đo IoU)
│   ├── processed/             # 8.293 ảnh crop PNG chia Train/Val/Test theo ảnh gốc (gitignored)
│   └── samples/               # Đủ 52 ảnh mẫu đại diện (00..51) + samples_manifest.json (kèm theo repo)
├── notebooks/                 # 01_eda .. 07_train_yolo_localizer (chạy trên Colab)
├── src/
│   ├── pipeline.py            # Đầu mối duy nhất: Input -> Localizer -> Preprocessor -> Classifier -> Result
│   ├── preprocessing.py       # Bilateral/Gaussian/Median, CLAHE (LAB-L), Resize, Normalize + ảnh trung gian
│   ├── camera.py              # Động cơ Camera giả lập: TemporalTracker (IoU) + vẽ nhãn tiếng Việt Pillow
│   ├── utils.py               # Nạp config/classes, cố định seed, đọc/ghi ảnh đường dẫn Unicode
│   ├── data/                  # eda.py, prepare_dataset.py, augment.py (cấm horizontal flip)
│   ├── localizers/            # full_image.py, yolo_localizer.py (YOLOv8n ONNX), geometry.py (IoU/NMS)
│   ├── classifiers/           # hog_svm.py, resnet50.py, mobilenetv2.py
│   ├── training/              # train_svm.py, train_keras.py (fine-tune 2GĐ + auto-resume)
│   └── evaluation/            # evaluate.py, evaluate_localizer.py, robustness.py, ablation.py, gradcam.py, benchmark_cpu.py
├── app/
│   ├── main.py                # Backend FastAPI (REST API + MJPEG Stream + Swagger /docs)
│   └── static/                # Frontend thuần 100% offline (index.html, styles.css, app.js)
├── weights/                   # Trọng số .keras/.joblib/.onnx (gitignored) + *_history.json
├── reports/
│   ├── figures/               # Toàn bộ biểu đồ PNG độ phân giải cao (Chương 2, 3, 5, 7)
│   └── tables/                # Toàn bộ bảng thống kê & báo cáo phân lớp CSV/JSON
├── tests/                     # 43 bài kiểm thử đơn vị & tích hợp với pytest
├── requirements-app.txt       # Thư viện chạy Web App Demo & kiểm thử (Windows CPU)
├── requirements-train.txt     # Thư viện huấn luyện trên Google Colab (GPU)
└── README.md
```

---

## Kiểm thử tự động

Chạy toàn bộ 43 bài kiểm thử (pipeline, tiền xử lý, augmentation, EDA, chia tập không rò rỉ, HOG+SVM, ResNet50/MobileNetV2, Grad-CAM, Robustness, YoloLocalizer, TemporalTracker và toàn bộ API FastAPI + MJPEG):

```powershell
pytest -v
```

---

## Tài liệu tham khảo (IEEE)

1. Bộ Giao thông Vận tải, *QCVN 41:2019/BGTVT — Quy chuẩn kỹ thuật quốc gia về báo hiệu đường bộ*, 2019.
2. M. Tam, "Vietnamese Traffic Signs Dataset," Kaggle. [Online]. Available: https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs
3. N. Dalal and B. Triggs, "Histograms of oriented gradients for human detection," in *Proc. IEEE CVPR*, 2005, pp. 886–893.
4. C. Cortes and V. Vapnik, "Support-vector networks," *Machine Learning*, vol. 20, no. 3, pp. 273–297, 1995.
5. K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE CVPR*, 2016, pp. 770–778.
6. M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, "MobileNetV2: Inverted residuals and linear bottlenecks," in *Proc. IEEE/CVF CVPR*, 2018, pp. 4510–4520.
7. K. Zuiderveld, "Contrast limited adaptive histogram equalization," in *Graphics Gems IV*, 1994, pp. 474–485.
8. R. R. Selvaraju et al., "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. IEEE ICCV*, 2017, pp. 618–626.
9. G. Jocher, A. Chaurasia, and J. Qiu, "Ultralytics YOLOv8," 2023. [Online]. Available: https://github.com/ultralytics/ultralytics
