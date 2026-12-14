"""Kiểm thử nhanh cho M1 (HOG + SVM) tích hợp trong TrafficSignPipeline."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.classifiers.hog_svm import HogSvmClassifier, extract_hog_features
from src.pipeline import TrafficSignPipeline
from src.utils import load_classes, load_config


def test_hog_feature_extraction_and_classifier_pipeline(tmp_path: Path) -> None:
    cfg = load_config("configs/config.yaml")
    classes_map = load_classes("configs/classes.json")
    hog_cfg = cfg["models"]["hog_svm"]

    # Tạo bộ dữ liệu giả 3 lớp (mỗi lớp 4 mẫu) để fit SVC nhanh trong 0.1s
    rng = np.random.default_rng(42)
    X_list, y_list = [], []
    for cid in (2, 7, 10):
        for _ in range(4):
            img = np.zeros((64, 64, 3), dtype=np.float32)
            # Tạo mẫu hình khác biệt theo từng lớp
            if cid == 2:
                img[20:44, 10:54, 0] = 1.0
            elif cid == 7:
                img[10:54, 20:44, 1] = 1.0
            else:
                img[15:50, 15:50, 2] = 1.0
            img = np.clip(img + rng.normal(0, 0.05, size=img.shape), 0, 1).astype(np.float32)
            X_list.append(extract_hog_features(img, hog_cfg))
            y_list.append(cid)

    X = np.asarray(X_list)
    y = np.asarray(y_list)
    assert X.shape == (12, 1764)

    model = Pipeline([("scaler", StandardScaler()), ("svm", SVC(probability=True, random_state=42))])
    model.fit(X, y)

    w_path = tmp_path / "hog_svm.joblib"
    joblib.dump({"model": model, "hog_cfg": hog_cfg}, w_path)

    clf = HogSvmClassifier(config=cfg, classes_map=classes_map, weights_path=w_path)
    pipe = TrafficSignPipeline(
        config=cfg,
        classifier_name="hog_svm",
        classifier=clf,
        classes_map=classes_map,
    )

    test_img_bgr = np.random.randint(0, 255, size=(100, 100, 3), dtype=np.uint8)
    result = pipe.process_frame(test_img_bgr, return_intermediates=True)
    assert len(result.predictions) == 1
    pred = result.predictions[0]
    assert pred.label_id in (2, 7, 10)
    assert 0.0 <= pred.confidence <= 1.0
    assert len(pred.top_k) == 3
    assert pred.group_name in ("Biển báo cấm", "Biển báo nguy hiểm", "Biển hiệu lệnh", "Biển chỉ dẫn")
