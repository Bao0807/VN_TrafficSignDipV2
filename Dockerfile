# =============================================================================
# Dockerfile — VN-Sign AI (FastAPI + YOLOv8n ONNX + MobileNetV2 / ResNet50 / HOG+SVM)
# Tự động tải 4 file trọng số từ GitHub Releases khi build trên Cloud (Azure / GitHub Actions).
# =============================================================================
FROM python:3.12-slim

# Cài thư viện hệ thống tối thiểu cho OpenCV, curl (tải weights) và font tiếng Việt cho khung Camera
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    libgomp1 \
    libglib2.0-0 \
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    TF_ENABLE_ONEDNN_OPTS=0 \
    CUDA_VISIBLE_DEVICES=-1 \
    KERAS_HOME=/tmp/keras_home \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# Bước 1: Cài đặt thư viện Python trước để tận dụng Docker layer cache
COPY requirements-docker.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-docker.txt

# Bước 2: Copy mã nguồn, cấu hình, 52 ảnh mẫu và biểu đồ/bảng báo cáo
COPY . .

# Bước 3: Tự động tải 4 file trọng số từ GitHub Releases nếu chưa có sẵn trong weights/
ARG WEIGHTS_BASE_URL="https://github.com/Bao0807/VN_TrafficSignDipV2/releases/download/v1.0-weights"
RUN mkdir -p weights && \
    for f in mobilenetv2_best.keras resnet50_best.keras hog_svm.joblib yolo_sign_localizer.onnx; do \
        if [ ! -f "weights/$f" ]; then \
            echo ">>> Đang tải weights/$f từ $WEIGHTS_BASE_URL/$f ..."; \
            curl -fSL --retry 3 "$WEIGHTS_BASE_URL/$f" -o "weights/$f"; \
        fi; \
    done && \
    ls -lh weights/

EXPOSE 8000

# Lắng nghe biến PORT nếu nền tảng cloud truyền vào, mặc định 8000 (Azure Container Apps)
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
