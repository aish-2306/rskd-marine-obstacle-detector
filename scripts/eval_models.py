"""Evaluate models on MODD splits with a single, consistent mAP50 and CPU timing harness.

Produces the 4-row results table required by RSKD Task CV-1:
  1. COCO baseline, no training  (Split B test)
  2. Your model                  (Split A test)
  3. Your model                  (Split B test)
  4. Your model, ONNX            (Split B test)

Note: Row 4 uses app/api/detector.py (MODDONNXDetector) directly, ensuring the
benchmark measures the exact same code path as the FastAPI service.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import winreg
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.api.detector import MODDONNXDetector  # noqa: E402


def get_cpu_name() -> str:
    try:
        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        )
        return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    except Exception:
        return platform.processor() or "Unknown CPU"


def load_gt_boxes(label_path: Path, img_w: int, img_h: int) -> np.ndarray:
    """Load YOLO normalized labels into Nx4 xyxy pixel boxes."""
    if not label_path.exists():
        return np.zeros((0, 4), dtype=np.float32)
    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return np.zeros((0, 4), dtype=np.float32)
    boxes = []
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        _, cx, cy, bw, bh = map(float, parts[:5])
        x1 = (cx - bw / 2.0) * img_w
        y1 = (cy - bh / 2.0) * img_h
        x2 = (cx + bw / 2.0) * img_w
        y2 = (cy + bh / 2.0) * img_h
        boxes.append([x1, y1, x2, y2])
    return np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)


def compute_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def compute_ap50(
    gt_by_image: dict[str, np.ndarray],
    preds_by_image: dict[str, np.ndarray],
    iou_thresh: float = 0.5,
    op_conf: float = 0.25,
) -> dict[str, float]:
    """Compute exact 101-point / continuous VOC-style AP@0.5 plus P/R/F1 at op_conf."""
    total_gt = sum(len(v) for v in gt_by_image.values())
    all_preds: list[tuple[float, str, np.ndarray]] = []
    for img_id, arr in preds_by_image.items():
        for row in arr:
            all_preds.append((float(row[4]), img_id, row[:4]))

    all_preds.sort(key=lambda x: x[0], reverse=True)
    if total_gt == 0 or not all_preds:
        return {
            "mAP50": 0.0,
            "precision_at_conf": 0.0,
            "recall_at_conf": 0.0,
            "f1_at_conf": 0.0,
            "tp_at_conf": 0,
            "fp_at_conf": 0,
            "fn_at_conf": int(total_gt),
            "total_gt": int(total_gt),
            "total_preds": len(all_preds),
        }

    matched: dict[str, np.ndarray] = {
        img_id: np.zeros(len(gt), dtype=bool) for img_id, gt in gt_by_image.items()
    }
    tp = np.zeros(len(all_preds), dtype=np.float64)
    fp = np.zeros(len(all_preds), dtype=np.float64)

    tp_op = 0
    fp_op = 0
    for i, (score, img_id, box) in enumerate(all_preds):
        gt = gt_by_image.get(img_id)
        if gt is None or len(gt) == 0:
            fp[i] = 1.0
            if score >= op_conf:
                fp_op += 1
            continue
        ious = compute_iou_matrix(box[None, :], gt)[0]
        best_j = int(np.argmax(ious))
        if ious[best_j] >= iou_thresh and not matched[img_id][best_j]:
            tp[i] = 1.0
            matched[img_id][best_j] = True
            if score >= op_conf:
                tp_op += 1
        else:
            fp[i] = 1.0
            if score >= op_conf:
                fp_op += 1

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / total_gt
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    # All-point interpolation (COCO/VOC2010+)
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for idx in range(len(mpre) - 2, -1, -1):
        mpre[idx] = max(mpre[idx], mpre[idx + 1])
    changes = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[changes + 1] - mrec[changes]) * mpre[changes + 1]))

    fn_op = total_gt - tp_op
    p_op = tp_op / max(1, tp_op + fp_op)
    r_op = tp_op / max(1, total_gt)
    f1_op = 2 * p_op * r_op / max(1e-12, p_op + r_op)

    return {
        "mAP50": round(ap, 4),
        "precision_at_conf": round(float(p_op), 4),
        "recall_at_conf": round(float(r_op), 4),
        "f1_at_conf": round(float(f1_op), 4),
        "tp_at_conf": int(tp_op),
        "fp_at_conf": int(fp_op),
        "fn_at_conf": int(fn_op),
        "total_gt": int(total_gt),
        "total_preds": len(all_preds),
    }


def load_test_set(dataset_dir: Path) -> tuple[list[Path], dict[str, np.ndarray]]:
    img_dir = dataset_dir / "images" / "test"
    lbl_dir = dataset_dir / "labels" / "test"
    img_paths = sorted(
        [p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
    )
    gt_by_image: dict[str, np.ndarray] = {}
    for p in img_paths:
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        gt_by_image[p.stem] = load_gt_boxes(lbl_dir / f"{p.stem}.txt", w, h)
    return img_paths, gt_by_image


def eval_yolo_pt_cpu(
    weights: str,
    img_paths: list[Path],
    gt_by_image: dict[str, np.ndarray],
    imgsz: int = 640,
    eval_conf: float = 0.01,
    op_conf: float = 0.25,
    iou: float = 0.45,
    classes: list[int] | None = None,
    warmup: int = 5,
) -> dict[str, Any]:
    model = YOLO(weights)
    preds_by_image: dict[str, np.ndarray] = {}
    times_ms: list[float] = []

    # Warmup on CPU
    for p in img_paths[:warmup]:
        img = cv2.imread(str(p))
        model.predict(img, imgsz=imgsz, conf=eval_conf, iou=iou, classes=classes, device="cpu", verbose=False)

    for p in img_paths:
        img = cv2.imread(str(p))
        t0 = time.perf_counter()
        res = model.predict(
            img,
            imgsz=imgsz,
            conf=eval_conf,
            iou=iou,
            classes=classes,
            device="cpu",
            verbose=False,
        )[0]
        elapsed = (time.perf_counter() - t0) * 1000.0
        times_ms.append(elapsed)
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            scores = res.boxes.conf.cpu().numpy()[:, None]
            preds_by_image[p.stem] = np.hstack([xyxy, scores]).astype(np.float32)
        else:
            preds_by_image[p.stem] = np.zeros((0, 5), dtype=np.float32)

    metrics = compute_ap50(gt_by_image, preds_by_image, iou_thresh=0.5, op_conf=op_conf)
    metrics["ms_per_frame_mean"] = round(float(np.mean(times_ms)), 2)
    metrics["ms_per_frame_median"] = round(float(np.median(times_ms)), 2)
    metrics["ms_per_frame_p95"] = round(float(np.percentile(times_ms, 95)), 2)
    metrics["num_test_images"] = len(img_paths)
    return metrics


def eval_onnx_cpu(
    onnx_path: Path,
    img_paths: list[Path],
    gt_by_image: dict[str, np.ndarray],
    imgsz: int = 640,
    eval_conf: float = 0.01,
    op_conf: float = 0.25,
    iou: float = 0.45,
    warmup: int = 5,
) -> dict[str, Any]:
    det = MODDONNXDetector(
        model_path=str(onnx_path),
        imgsz=imgsz,
        iou_threshold=iou,
        default_conf=op_conf,
    )
    preds_by_image: dict[str, np.ndarray] = {}
    times_ms: list[float] = []

    for p in img_paths[:warmup]:
        img = cv2.imread(str(p))
        det.predict(img, conf_threshold=eval_conf)

    for p in img_paths:
        img = cv2.imread(str(p))
        dets, elapsed = det.predict(img, conf_threshold=eval_conf, return_timing=True)
        times_ms.append(elapsed)
        if dets:
            arr = np.array([[d.x1, d.y1, d.x2, d.y2, d.score] for d in dets], dtype=np.float32)
        else:
            arr = np.zeros((0, 5), dtype=np.float32)
        preds_by_image[p.stem] = arr

    metrics = compute_ap50(gt_by_image, preds_by_image, iou_thresh=0.5, op_conf=op_conf)
    metrics["ms_per_frame_mean"] = round(float(np.mean(times_ms)), 2)
    metrics["ms_per_frame_median"] = round(float(np.median(times_ms)), 2)
    metrics["ms_per_frame_p95"] = round(float(np.percentile(times_ms, 95)), 2)
    metrics["num_test_images"] = len(img_paths)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark COCO baseline, Split A, Split B, and ONNX on CPU.")
    parser.add_argument("--mode", choices=["baseline", "all"], default="all")
    parser.add_argument("--base-model", type=str, default="yolo11n.pt")
    parser.add_argument("--weights-a", type=str, default="runs/detect/modd_split_a/weights/best.pt")
    parser.add_argument("--weights-b", type=str, default="runs/detect/modd_split_b/weights/best.pt")
    parser.add_argument("--onnx-b", type=Path, default=Path("artifacts/models/modd_split_b.onnx"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--op-conf", type=float, default=0.25)
    parser.add_argument("--out", type=Path, default=Path("artifacts/metrics/results_table.json"))
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    imgs_b, gt_b = load_test_set(Path("data/yolo/split_b"))
    cpu_name = get_cpu_name()
    env_info = {
        "cpu_name": cpu_name,
        "logical_cores": os.cpu_count(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "imgsz": args.imgsz,
        "eval_conf_for_ap": 0.01,
        "operating_conf": args.op_conf,
        "nms_iou": 0.45,
        "timing_note": "Mean wall-clock CPU inference time per 640x480 frame (preprocess + forward + postprocess), after 5 warmup frames.",
    }

    print(f"Benchmarking on CPU: {cpu_name} ({os.cpu_count()} logical threads)")
    results: dict[str, Any] = {"environment": env_info, "rows": []}

    print("\n[1/4] COCO baseline (boat class=8 only) on Split B test...")
    base_metrics = eval_yolo_pt_cpu(
        args.base_model, imgs_b, gt_b, imgsz=args.imgsz, op_conf=args.op_conf, classes=[8]
    )
    print(json.dumps(base_metrics, indent=2))
    results["rows"].append(
        {"model": "COCO baseline, no training", "split": "B (whole sequences)", **base_metrics}
    )

    if args.mode == "baseline":
        out_base = args.out.parent / "baseline_split_b.json"
        out_base.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved baseline -> {out_base}")
        return

    imgs_a, gt_a = load_test_set(Path("data/yolo/split_a"))
    print("\n[2/4] Trained model (Split A) on Split A test...")
    m_a = eval_yolo_pt_cpu(args.weights_a, imgs_a, gt_a, imgsz=args.imgsz, op_conf=args.op_conf)
    print(json.dumps(m_a, indent=2))
    results["rows"].append({"model": "Your model (YOLO11n)", "split": "A (random frames)", **m_a})

    print("\n[3/4] Trained model (Split B) on Split B test...")
    m_b = eval_yolo_pt_cpu(args.weights_b, imgs_b, gt_b, imgsz=args.imgsz, op_conf=args.op_conf)
    print(json.dumps(m_b, indent=2))
    results["rows"].append({"model": "Your model (YOLO11n)", "split": "B (whole sequences)", **m_b})

    print("\n[4/4] Trained model, ONNX (Split B) on Split B test via app/api/detector.py...")
    m_onnx = eval_onnx_cpu(args.onnx_b, imgs_b, gt_b, imgsz=args.imgsz, op_conf=args.op_conf)
    print(json.dumps(m_onnx, indent=2))
    results["rows"].append({"model": "Your model, ONNX", "split": "B (whole sequences)", **m_onnx})

    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full 4-row results table -> {args.out}")


if __name__ == "__main__":
    main()
