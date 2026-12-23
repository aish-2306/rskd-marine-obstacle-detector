"""Shared ONNX Runtime (CPU) obstacle detector used by both API and evaluation.

Keeping preprocessing, inference, and postprocessing in a single module
guarantees that the FastAPI service produces the exact same bounding boxes
as the offline evaluation and parity scripts.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort


@dataclass(frozen=True)
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int = 0
    label: str = "obstacle"

    def to_dict(self) -> dict[str, Any]:
        return {
            "x1": round(float(self.x1), 2),
            "y1": round(float(self.y1), 2),
            "x2": round(float(self.x2), 2),
            "y2": round(float(self.y2), 2),
            "score": round(float(self.score), 4),
            "class_id": int(self.class_id),
            "label": self.label,
        }


def letterbox(
    image: np.ndarray,
    new_shape: int = 640,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize and pad image while keeping aspect ratio (YOLO standard letterbox)."""
    h, w = image.shape[:2]
    r = min(new_shape / h, new_shape / w)
    new_unpad_w = int(round(w * r))
    new_unpad_h = int(round(h * r))
    dw = (new_shape - new_unpad_w) / 2.0
    dh = (new_shape - new_unpad_h) / 2.0

    if (w, h) != (new_unpad_w, new_unpad_h):
        image = cv2.resize(image, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, r, (dw, dh)


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Pure-NumPy Non-Maximum Suppression (avoids PyTorch/torchvision dependency)."""
    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    return keep


def draw_detections(
    image_bgr: np.ndarray,
    detections: list[Detection],
    color: tuple[int, int, int] = (0, 210, 120),
) -> np.ndarray:
    """Draw bounding boxes and confidence labels onto a copy of the BGR image."""
    canvas = image_bgr.copy()
    for det in detections:
        x1, y1 = int(round(det.x1)), int(round(det.y1))
        x2, y2 = int(round(det.x2)), int(round(det.y2))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        text = f"{det.label} {det.score:.2f}"
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y_text = max(y1 - 6, th + 4)
        cv2.rectangle(
            canvas,
            (x1, y_text - th - 4),
            (x1 + tw + 6, y_text + baseline - 1),
            color,
            -1,
        )
        cv2.putText(
            canvas,
            text,
            (x1 + 3, y_text - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (10, 20, 18),
            1,
            cv2.LINE_AA,
        )
    return canvas


class MODDONNXDetector:
    """Single-class marine obstacle detector backed by ONNX Runtime CPU."""

    def __init__(
        self,
        model_path: str,
        imgsz: int = 640,
        iou_threshold: float = 0.45,
        default_conf: float = 0.25,
        intra_op_threads: int | None = None,
        model_name: str = "modd-yolo11n-split-b",
        model_version: str = "1.0.0",
    ) -> None:
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"ONNX model not found at: {model_path}")

        self.model_path = model_path
        self.imgsz = imgsz
        self.iou_threshold = iou_threshold
        self.default_conf = default_conf
        self.model_name = model_name
        self.model_version = model_version

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_threads is not None and intra_op_threads > 0:
            sess_opts.intra_op_num_threads = intra_op_threads

        self.session = ort.InferenceSession(
            model_path,
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        inp_shape = self.session.get_inputs()[0].shape
        if (
            len(inp_shape) == 4
            and isinstance(inp_shape[2], int)
            and isinstance(inp_shape[3], int)
            and inp_shape[2] == inp_shape[3]
        ):
            self.imgsz = inp_shape[2]

    def preprocess(self, image_bgr: np.ndarray) -> tuple[np.ndarray, float, tuple[float, float]]:
        img, ratio, pad = letterbox(image_bgr, new_shape=self.imgsz)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        blob = img_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, axis=0)
        return np.ascontiguousarray(blob), ratio, pad

    def postprocess(
        self,
        raw_output: np.ndarray,
        orig_shape: tuple[int, int],
        ratio: float,
        pad: tuple[float, float],
        conf_threshold: float,
        max_det: int = 300,
    ) -> list[Detection]:
        """Decode Ultralytics YOLOv8/YOLO11 ONNX output shape (1, 4+nc, N) or (1, N, 6)."""
        pred = raw_output[0]
        orig_h, orig_w = orig_shape
        dw, dh = pad

        if pred.ndim == 2 and pred.shape[1] == 6:
            # End-to-end NMS format: [x1, y1, x2, y2, score, class_id]
            mask = pred[:, 4] >= conf_threshold
            pred = pred[mask]
            if len(pred) == 0:
                return []
            boxes = pred[:, :4].copy()
            scores = pred[:, 4].astype(np.float32)
            class_ids = pred[:, 5].astype(np.int32)
            keep = np.argsort(scores)[::-1][:max_det]
        else:
            # Standard Ultralytics format: (4 + nc, num_anchors)
            if pred.shape[0] < pred.shape[1]:
                pred = pred.T  # (num_anchors, 4 + nc)
            cx = pred[:, 0]
            cy = pred[:, 1]
            bw = pred[:, 2]
            bh = pred[:, 3]
            cls_scores = pred[:, 4:]
            if cls_scores.shape[1] == 1:
                scores = cls_scores[:, 0]
                class_ids = np.zeros_like(scores, dtype=np.int32)
            else:
                class_ids = np.argmax(cls_scores, axis=1).astype(np.int32)
                scores = cls_scores[np.arange(cls_scores.shape[0]), class_ids]

            mask = scores >= conf_threshold
            if not np.any(mask):
                return []

            cx, cy, bw, bh = cx[mask], cy[mask], bw[mask], bh[mask]
            scores = scores[mask].astype(np.float32)
            class_ids = class_ids[mask]

            boxes = np.stack(
                [cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0],
                axis=1,
            )
            keep = nms_boxes(boxes, scores, self.iou_threshold)[:max_det]

        detections: list[Detection] = []
        for idx in keep:
            x1 = (boxes[idx, 0] - dw) / ratio
            y1 = (boxes[idx, 1] - dh) / ratio
            x2 = (boxes[idx, 2] - dw) / ratio
            y2 = (boxes[idx, 3] - dh) / ratio
            x1 = float(np.clip(x1, 0.0, orig_w))
            y1 = float(np.clip(y1, 0.0, orig_h))
            x2 = float(np.clip(x2, 0.0, orig_w))
            y2 = float(np.clip(y2, 0.0, orig_h))
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(
                Detection(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    score=float(scores[idx]),
                    class_id=int(class_ids[idx]),
                    label="obstacle",
                )
            )
        return detections

    def predict(
        self,
        image_bgr: np.ndarray,
        conf_threshold: float | None = None,
        return_timing: bool = False,
    ) -> list[Detection] | tuple[list[Detection], float]:
        if conf_threshold is None:
            conf_threshold = self.default_conf
        t0 = time.perf_counter()
        blob, ratio, pad = self.preprocess(image_bgr)
        raw = self.session.run([self.output_name], {self.input_name: blob})[0]
        dets = self.postprocess(raw, image_bgr.shape[:2], ratio, pad, conf_threshold)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if return_timing:
            return dets, elapsed_ms
        return dets
