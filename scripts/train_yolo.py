"""Train the exact same small YOLO architecture identically on Split A and Split B.

All hyperparameters are selected based on validation performance, never test data.
Saves training logs (results.csv, args.yaml, summary JSON) under artifacts/logs/.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import torch
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO on MODD Split A or Split B.")
    parser.add_argument("--split", choices=["a", "b"], required=True)
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="Pretrained backbone checkpoint")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    if args.device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    data_yaml = Path(f"data/yolo/split_{args.split}/split_{args.split}.yaml")
    if not data_yaml.exists():
        raise FileNotFoundError(f"Missing dataset YAML: {data_yaml}. Run scripts/prepare_modd.py first.")

    run_name = f"modd_split_{args.split}"
    project_dir = Path("runs/detect")
    log_dir = Path("artifacts/logs") / run_name
    log_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Training {args.model} on Split {args.split.upper()} | device={device} | epochs={args.epochs} | imgsz={args.imgsz} | batch={args.batch} ===")
    t0 = time.time()

    model = YOLO(args.model)
    results = model.train(
        data=str(data_yaml.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        seed=args.seed,
        deterministic=True,
        workers=args.workers,
        device=device,
        project=str(project_dir.resolve()),
        name=run_name,
        exist_ok=True,
        # Mild, physically sensible marine augmentations (identical for A & B)
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        degrees=3.0,     # small boat roll
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        flipud=0.0,      # water is always below sky
        mosaic=0.8,
        mixup=0.0,
        close_mosaic=10,
        plots=True,
        verbose=True,
    )
    elapsed_min = (time.time() - t0) / 60.0

    # Copy lightweight logs & key plots into committed artifacts/logs/
    save_dir = Path(results.save_dir)
    for fname in ("results.csv", "args.yaml", "results.png", "PR_curve.png", "confusion_matrix.png", "BoxPR_curve.png"):
        src = save_dir / fname
        if src.exists():
            shutil.copy2(src, log_dir / fname)

    # Save best.pt path and val metrics summary
    best_pt = save_dir / "weights" / "best.pt"
    val_metrics = {
        "split": args.split,
        "model_arch": args.model,
        "device_used": device,
        "epochs_requested": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "seed": args.seed,
        "training_minutes": round(elapsed_min, 2),
        "best_pt": str(best_pt),
        "val_map50": round(float(results.results_dict.get("metrics/mAP50(B)", 0.0)), 4),
        "val_map50_95": round(float(results.results_dict.get("metrics/mAP50-95(B)", 0.0)), 4),
        "val_precision": round(float(results.results_dict.get("metrics/precision(B)", 0.0)), 4),
        "val_recall": round(float(results.results_dict.get("metrics/recall(B)", 0.0)), 4),
    }
    (log_dir / "train_summary.json").write_text(json.dumps(val_metrics, indent=2), encoding="utf-8")
    print(f"Finished Split {args.split.upper()} in {elapsed_min:.2f} min -> {json.dumps(val_metrics, indent=2)}")


if __name__ == "__main__":
    main()
