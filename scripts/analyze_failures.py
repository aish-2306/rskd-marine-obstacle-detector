"""Select 5 diverse failure cases from Split B test set using the exported ONNX model.

Saves clear visual overlays (Green = Ground Truth, Red = Predicted) to artifacts/failures/
along with structured metadata JSON so each failure can be grounded in the actual image.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.api.detector import MODDONNXDetector  # noqa: E402
from scripts.eval_models import compute_iou_matrix, load_gt_boxes  # noqa: E402


def draw_comparison(
    img_bgr: np.ndarray,
    gt_boxes: np.ndarray,
    pred_boxes: list[tuple[float, float, float, float, float]],
    title: str,
) -> np.ndarray:
    canvas = img_bgr.copy()
    # Ground truth in green
    for b in gt_boxes:
        x1, y1, x2, y2 = map(int, map(round, b))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 230, 80), 2)
        cv2.putText(canvas, "GT", (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 230, 80), 1, cv2.LINE_AA)
    # Predictions in red/orange
    for (x1, y1, x2, y2, s) in pred_boxes:
        cv2.rectangle(canvas, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), (30, 60, 255), 2)
        cv2.putText(
            canvas,
            f"Pred {s:.2f}",
            (int(round(x1)), min(canvas.shape[0] - 6, int(round(y2)) + 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (30, 60, 255),
            1,
            cv2.LINE_AA,
        )
    # Header bar
    bar = np.zeros((34, canvas.shape[1], 3), dtype=np.uint8)
    cv2.putText(bar, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack([bar, canvas])


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Split B ONNX failures and save 5 examples.")
    parser.add_argument("--onnx", type=Path, default=Path("artifacts/models/modd_split_b.onnx"))
    parser.add_argument("--test-dir", type=Path, default=Path("data/yolo/split_b"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/failures"))
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    det = MODDONNXDetector(str(args.onnx), default_conf=args.conf)

    img_dir = args.test_dir / "images" / "test"
    lbl_dir = args.test_dir / "labels" / "test"
    img_paths = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])

    scored: list[dict[str, Any]] = []
    for p in img_paths:
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        gt = load_gt_boxes(lbl_dir / f"{p.stem}.txt", w, h)
        dets = det.predict(img, conf_threshold=args.conf)
        preds = [(d.x1, d.y1, d.x2, d.y2, d.score) for d in dets]
        pred_arr = np.array([[d.x1, d.y1, d.x2, d.y2] for d in dets], dtype=np.float32) if dets else np.zeros((0, 4), dtype=np.float32)

        iou_mat = compute_iou_matrix(pred_arr, gt)
        tp = 0
        matched_gt = set()
        max_bad_iou = 0.0
        for i in range(len(pred_arr)):
            if len(gt) == 0:
                continue
            j = int(np.argmax(iou_mat[i]))
            best_iou = float(iou_mat[i, j])
            if best_iou >= 0.5 and j not in matched_gt:
                tp += 1
                matched_gt.add(j)
            elif best_iou > max_bad_iou:
                max_bad_iou = best_iou
        fp = len(pred_arr) - tp
        fn = len(gt) - tp
        max_pred_score = max((pr[4] for pr in preds), default=0.0)
        min_gt_area = float(np.min((gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1]))) if len(gt) > 0 else None

        scored.append(
            {
                "stem": p.stem,
                "path": str(p),
                "gt_count": int(len(gt)),
                "pred_count": int(len(preds)),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "max_bad_iou": round(max_bad_iou, 3),
                "max_pred_score": round(max_pred_score, 3),
                "min_gt_area": round(min_gt_area, 1) if min_gt_area is not None else None,
                "gt_boxes": gt.tolist(),
                "pred_boxes": preds,
            }
        )

    # Pick 5 diverse, informative failures across distinct frames/sequences
    chosen: list[tuple[str, dict[str, Any]]] = []
    used_stems: set[str] = set()

    def pick_one(tag: str, candidates: list[dict[str, Any]]) -> None:
        for c in candidates:
            if c["stem"] not in used_stems:
                used_stems.add(c["stem"])
                chosen.append((tag, c))
                return

    # 1. Pure false positive on negative frame (highest confidence FP)
    pick_one(
        "false_positive_negative_frame",
        sorted([s for s in scored if s["gt_count"] == 0 and s["fp"] > 0], key=lambda x: x["max_pred_score"], reverse=True),
    )
    # 2. Small-object false negative (missed smallest GT box)
    pick_one(
        "false_negative_small_object",
        sorted([s for s in scored if s["fn"] > 0 and s["min_gt_area"] is not None], key=lambda x: x["min_gt_area"]),
    )
    # 3. Localization / bad box (IoU between 0.1 and 0.5)
    pick_one(
        "bad_localization_low_iou",
        sorted([s for s in scored if 0.08 <= s["max_bad_iou"] < 0.5], key=lambda x: x["max_bad_iou"], reverse=True),
    )
    # 4. Missed obstacle with high GT count (different frame index)
    pick_one(
        "false_negative_crowded_or_large",
        sorted([s for s in scored if s["fn"] > 0 and s["gt_count"] >= 2], key=lambda x: x["fn"], reverse=True),
    )
    # 5. Another high-confidence false positive or missed obstacle from a different sequence if possible
    seq_used = {c["stem"].rsplit("_", 1)[0] for _, c in chosen}
    pick_one(
        "extra_error_diverse",
        sorted(
            [s for s in scored if (s["fp"] > 0 or s["fn"] > 0)],
            key=lambda x: (x["stem"].rsplit("_", 1)[0] in seq_used, -(x["fp"] + x["fn"])),
        ),
    )

    # Backfill if fewer than 5
    for s in sorted(scored, key=lambda x: -(x["fp"] + x["fn"])):
        if len(chosen) >= 5:
            break
        if s["stem"] not in used_stems and (s["fp"] + s["fn"]) > 0:
            used_stems.add(s["stem"])
            chosen.append(("additional_failure", s))

    manifest = []
    for idx, (tag, item) in enumerate(chosen, start=1):
        img = cv2.imread(item["path"])
        gt = np.array(item["gt_boxes"], dtype=np.float32) if item["gt_boxes"] else np.zeros((0, 4), dtype=np.float32)
        title = f"Failure {idx}: {item['stem']} [{tag}] | GT={item['gt_count']} TP={item['tp']} FP={item['fp']} FN={item['fn']}"
        vis = draw_comparison(img, gt, item["pred_boxes"], title)
        out_png = args.out_dir / f"failure_{idx}_{tag}.png"
        cv2.imwrite(str(out_png), vis)
        manifest.append(
            {
                "id": idx,
                "category": tag,
                "image_file": out_png.name,
                "source_frame": item["stem"],
                "gt_count": item["gt_count"],
                "pred_count": item["pred_count"],
                "tp": item["tp"],
                "fp": item["fp"],
                "fn": item["fn"],
                "max_bad_iou": item["max_bad_iou"],
                "max_pred_score": item["max_pred_score"],
                "min_gt_area_px": item["min_gt_area"],
            }
        )
        print(f"Saved {out_png.name}: GT={item['gt_count']} TP={item['tp']} FP={item['fp']} FN={item['fn']} max_bad_iou={item['max_bad_iou']}")

    (args.out_dir / "failures.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
