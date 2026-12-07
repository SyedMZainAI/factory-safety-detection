"""
YOLOv8 inference with two interchangeable back-ends:

* .onnx -> onnxruntime + OpenCV (default: light install, no PyTorch needed)
* .pt   -> ultralytics (use any YOLOv8 model, e.g. one trained on real factory footage)

Class names are read from the model, so a real model only needs to use the same
class names (person / helmet / head / vest / garment / ruler) for the rules to work.
"""
from __future__ import annotations

import ast
import time
from pathlib import Path

import cv2
import numpy as np

from .analysis import Detection
from .config import CLASSES


def letterbox(img: np.ndarray, size: int):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size, 3), 114, np.uint8)
    out[top:top + nh, left:left + nw] = resized
    return out, r, left, top


class Detector:
    def __init__(self, weights: str | Path, conf: float = 0.25, iou: float = 0.5):
        self.path = Path(weights)
        self.conf, self.iou = conf, iou
        self.backend = "onnx" if self.path.suffix == ".onnx" else "ultralytics"
        self.last_ms = 0.0
        if self.backend == "onnx":
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.sess = ort.InferenceSession(str(self.path), so, providers=ort.get_available_providers())
            inp = self.sess.get_inputs()[0]
            self.input_name = inp.name
            self.imgsz = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 640
            meta = self.sess.get_modelmeta().custom_metadata_map
            self.names = [v for _, v in sorted(ast.literal_eval(meta["names"]).items())] if "names" in meta else CLASSES
        else:
            from ultralytics import YOLO

            self.model = YOLO(str(self.path))
            self.names = [self.model.names[i] for i in sorted(self.model.names)]
            self.imgsz = 640

    def info(self) -> dict:
        return {"weights": self.path.name, "backend": self.backend, "imgsz": self.imgsz, "classes": self.names}

    def __call__(self, img: np.ndarray) -> list[Detection]:
        t0 = time.perf_counter()
        dets = self._onnx(img) if self.backend == "onnx" else self._ultra(img)
        self.last_ms = (time.perf_counter() - t0) * 1000
        return dets

    # ------------------------------------------------------------------ backends
    def _ultra(self, img):
        res = self.model.predict(img, conf=self.conf, iou=self.iou, imgsz=self.imgsz, verbose=False)[0]
        out = []
        for (x0, y0, x1, y1), c, k in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()):
            out.append(Detection(self.names[int(k)], float(c), (x0, y0, x1, y1)))
        return out

    def _onnx(self, img):
        lb, r, left, top = letterbox(img, self.imgsz)
        blob = cv2.dnn.blobFromImage(lb, 1 / 255.0, swapRB=True)
        pred = self.sess.run(None, {self.input_name: blob})[0][0]  # (4+nc, N)
        pred = pred.T
        scores = pred[:, 4:]
        cls = scores.argmax(1)
        conf = scores[np.arange(len(cls)), cls]
        keep = conf >= self.conf
        if not keep.any():
            return []
        boxes, conf, cls = pred[keep, :4], conf[keep], cls[keep]
        xywh = boxes.copy()
        xywh[:, 0] -= xywh[:, 2] / 2
        xywh[:, 1] -= xywh[:, 3] / 2
        idx = cv2.dnn.NMSBoxesBatched(xywh.tolist(), conf.tolist(), cls.tolist(), self.conf, self.iou)
        h, w = img.shape[:2]
        out = []
        for i in np.array(idx).reshape(-1):
            x, y, bw, bh = xywh[i]
            x0 = np.clip((x - left) / r, 0, w)
            y0 = np.clip((y - top) / r, 0, h)
            x1 = np.clip((x + bw - left) / r, 0, w)
            y1 = np.clip((y + bh - top) / r, 0, h)
            out.append(Detection(self.names[int(cls[i])], float(conf[i]), (float(x0), float(y0), float(x1), float(y1))))
        return out


def find_default_weights(root: Path) -> Path | None:
    for name in ("factory_safety.onnx", "factory_safety.pt"):
        p = root / "models" / name
        if p.exists():
            return p
    return None
