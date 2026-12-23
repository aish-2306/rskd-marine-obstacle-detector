"""Export the trained Split B PyTorch model to ONNX and verify PyTorch-vs-ONNX parity.

Copies the exported model to artifacts/models/modd_split_b.onnx and checks that the
shared ONNX Runtime CPU detector (app/api/detector.py) matches PyTorch boxes on
sample Split B test images.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.api.detector import MODDONNXDetector  # noqa: E402


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Split B YOLO model to ONNX and verify parity.")
    parser.add_argument("--weights", type=Path, default=Path("runs/detect/modd_split_b/weights/best.pt"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/models/modd_split_b.onnx"))
    parser.add_argument("--test-dir", type=Path, default=Path("data/yolo/split_b/images/test"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--num-parity-images", type=int, default=20)
    args = parser.parse_args()

    if not args.weights.exists():
        raise FileNotFoundError(f"Split B weights not found: {args.weights}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pt_model = YOLO(str(args.weights))

    print(f"Exporting {args.weights} -> ONNX (opset=17, dynamic=False, simplify=True)...")
    exported_path = Path(
        pt_model.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=17,
            simplify=True,
            dynamic=False,
        )
    )
    shutil.copy2(exported_path, args.out)
    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"Saved ONNX model -> {args.out} ({size_mb:.2f} MB)")

    # Parity check between PyTorch CPU and shared MODDONNXDetector
    onnx_det = MODDONNXDetector(
        model_path=str(args.out),
        imgsz=args.imgsz,
        iou_threshold=args.iou,
        default_conf=args.conf,
    )

    test_imgs = sorted(
        [p for p in args.test_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )
    step = max(1, len(test_imgs) // args.num_parity_images)
    sample_imgs = test_imgs[::step][: args.num_parity_images]

    pt_total = 0
    onnx_total = 0
    matched = 0
    ious = []
    score_diffs = []
    per_image = []

    for img_path in sample_imgs:
        img = cv2.imread(str(img_path))
        pt_res = pt_model.predict(
            img, imgsz=args.imgsz, conf=args.conf, iou=args.iou, device="cpu", verbose=False
        )[0]
        pt_boxes = [
            (float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(s))
            for b, s in zip(pt_res.boxes.xyxy.cpu().numpy(), pt_res.boxes.conf.cpu().numpy())
        ]
        onnx_boxes = onnx_det.predict(img, conf_threshold=args.conf)

        pt_total += len(pt_boxes)
        onnx_total += len(onnx_boxes)

        used = set()
        img_ious = []
        for pb in pt_boxes:
            best_iou = 0.0
            best_j = -1
            for j, ob in enumerate(onnx_boxes):
                if j in used:
                    continue
                iou_val = box_iou(pb[:4], (ob.x1, ob.y1, ob.x2, ob.y2))
                if iou_val > best_iou:
                    best_iou = iou_val
                    best_j = j
            if best_j >= 0 and best_iou >= 0.5:
                used.add(best_j)
                matched += 1
                ious.append(best_iou)
                img_ious.append(best_iou)
                score_diffs.append(abs(pb[4] - onnx_boxes[best_j].score))

        per_image.append(
            {
                "image": img_path.name,
                "pt_count": len(pt_boxes),
                "onnx_count": len(onnx_boxes),
                "mean_matched_iou": round(float(np.mean(img_ious)), 4) if img_ious else None,
            }
        )

    parity = {
        "onnx_model": str(args.out),
        "onnx_size_mb": round(size_mb, 2),
        "images_checked": len(sample_imgs),
        "conf_threshold": args.conf,
        "iou_threshold": args.iou,
        "pt_boxes_total": pt_total,
        "onnx_boxes_total": onnx_total,
        "matched_boxes": matched,
        "match_rate": round(matched / max(1, pt_total), 4),
        "mean_iou": round(float(np.mean(ious)), 4) if ious else None,
        "mean_abs_score_diff": round(float(np.mean(score_diffs)), 5) if score_diffs else None,
        "max_abs_score_diff": round(float(np.max(score_diffs)), 5) if score_diffs else None,
        "per_image": per_image,
    }
    out_json = Path("artifacts/metrics/parity_check.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(parity, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in parity.items() if k != "per_image"}, indent=2))


if __name__ == "__main__":
    main()
