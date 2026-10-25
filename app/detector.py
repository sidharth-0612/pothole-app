"""Detector wrappers. Both return [(x1, y1, x2, y2, conf)] for one BGR frame."""
import cv2
import numpy as np

from . import config


class YoloDetector:
    def __init__(self):
        from ultralytics import YOLO  # imported here so the mock detector works without it
        self.model = YOLO(config.MODEL_PATH)
        trained = ((getattr(self.model, "ckpt", None) or {}).get("train_args") or {}).get("imgsz")
        self.imgsz = int(config.IMGSZ or trained or 640)
        print(f"[detector] weights={config.MODEL_PATH} imgsz={self.imgsz} "
              f"(trained at {trained}, override with IMGSZ)")

    def __call__(self, frame):
        res = self.model.predict(frame, imgsz=self.imgsz, conf=config.CONF_THRESHOLD, verbose=False)[0]
        out = []
        for b in res.boxes:
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
            out.append((x1, y1, x2, y2, float(b.conf[0])))
        return out


class MockDetector:
    """Finds very dark blobs. Only for testing the pipeline with the synthetic demo video."""

    def __call__(self, frame):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, m = cv2.threshold(g, 40, 255, cv2.THRESH_BINARY_INV)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if w * h > 400:
                out.append((x, y, x + w, y + h, 0.80))
        return out


_cached = None


def get_detector():
    global _cached
    if _cached is None:
        _cached = MockDetector() if config.DETECTOR == "mock" else YoloDetector()
    return _cached


def annotate(frame, box, label):
    img = frame.copy()
    x1, y1, x2, y2 = (int(v) for v in box)
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 255), 3)
    cv2.putText(img, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2)
    h, w = img.shape[:2]
    if w > 960:
        img = cv2.resize(img, (960, int(h * 960 / w)))
    return img
