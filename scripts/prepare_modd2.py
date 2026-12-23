"""Prepare downloaded MODD2 12-sequence left-camera subset for YOLO training.

Key verified MODD2 format details:
  - Per-frame .mat file under annotations_v2_redone/<seq>/ground_truth/<frame>L.mat
  - Key 'annotations' struct with fields 'sea_edge' (Nx2 polygon) and 'obstacles' (Mx4)
  - Bounding box format is [x, y, w, h] in native 1278x958 pixel coordinates (top-left + size)
  - Frames are resized cleanly to 640x480 to match RSKD Task CV-1 specs and CPU benchmark target

Splits:
  - Split A (Leaky/Random): randomly shuffles all sampled frames across train/val/test
    (matching Split B's exact frame counts). Adjacent frames from the same outing leak!
  - Split B (Honest/Outing- & Sequence-held-out): holds out entire sequences from
    completely unseen boat outings (train: kope67/71/82, val: kope75, test: kope81).
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
from scipy.io import loadmat

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_modd2_mat(mat_path: Path) -> tuple[list[tuple[float, float, float, float]], np.ndarray]:
    """Return list of (x1, y1, x2, y2) obstacle boxes and sea_edge polygon from a MODD2 .mat file."""
    mat = loadmat(str(mat_path), squeeze_me=False, struct_as_record=False)
    ann = mat["annotations"].flat[0]
    sea_edge = np.asarray(ann.sea_edge) if hasattr(ann, "sea_edge") else np.zeros((0, 2))
    obs = np.asarray(ann.obstacles) if hasattr(ann, "obstacles") else np.zeros((0, 4))
    boxes: list[tuple[float, float, float, float]] = []
    if obs.size > 0:
        obs = obs.astype(np.float64)
        if obs.ndim == 1 and obs.shape[0] >= 4:
            obs = obs[None, :]
        for row in obs:
            x, y, w, h = row[0], row[1], row[2], row[3]
            if not np.all(np.isfinite([x, y, w, h])) or w <= 0 or h <= 0:
                continue
            boxes.append((float(x), float(y), float(x + w), float(y + h)))
    return boxes, sea_edge


def scale_and_clamp_boxes(
    boxes_xyxy: list[tuple[float, float, float, float]],
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
    min_side_px: float = 2.0,
) -> tuple[list[tuple[float, float, float, float]], int]:
    sx = dst_w / float(src_w)
    sy = dst_h / float(src_h)
    valid: list[tuple[float, float, float, float]] = []
    dropped = 0
    for (x1, y1, x2, y2) in boxes_xyxy:
        nx1 = float(np.clip(x1 * sx, 0.0, dst_w - 1))
        ny1 = float(np.clip(y1 * sy, 0.0, dst_h - 1))
        nx2 = float(np.clip(x2 * sx, 0.0, dst_w))
        ny2 = float(np.clip(y2 * sy, 0.0, dst_h))
        if (nx2 - nx1) < min_side_px or (ny2 - ny1) < min_side_px:
            dropped += 1
            continue
        valid.append((nx1, ny1, nx2, ny2))
    return valid, dropped


def write_yolo_label(
    label_path: Path,
    boxes_xyxy: list[tuple[float, float, float, float]],
    w: int,
    h: int,
) -> None:
    lines = []
    for (x1, y1, x2, y2) in boxes_xyxy:
        cx = ((x1 + x2) / 2.0) / w
        cy = ((y1 + y2) / 2.0) / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def save_eda_grid(
    records: list[dict[str, Any]],
    out_dir: Path,
    seed: int = 42,
    dst_w: int = 640,
    dst_h: int = 480,
) -> list[str]:
    """Draw bounding boxes (and sea_edge line) on 20 random frames for visual sanity check."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    chosen = rng.sample(records, min(20, len(records)))

    fig, axes = plt.subplots(4, 5, figsize=(20, 12))
    axes = axes.flatten()
    inspected: list[str] = []

    for ax, rec in zip(axes, chosen):
        img = cv2.imread(rec["image_path"])
        img = cv2.resize(img, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        for (x1, y1, x2, y2) in rec["boxes_640"]:
            cv2.rectangle(img_rgb, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), (0, 255, 110), 2)
        ax.imshow(img_rgb)
        tag = f"{rec['seq'][:15]}#{rec['stem']} (n={len(rec['boxes_640'])})"
        ax.set_title(tag, fontsize=8)
        ax.axis("off")
        inspected.append(f"{rec['seq']}/{rec['stem']} (boxes={len(rec['boxes_640'])}, raw={rec['raw_box_count']})")

    for ax in axes[len(chosen) :]:
        ax.axis("off")

    fig.suptitle(
        "MODD2 Visual Sanity Check — 20 Random Sampled Frames (640x480, Green = obstacle GT)",
        fontsize=13,
    )
    plt.tight_layout()
    grid_path = out_dir / "eda_20_random_frames.png"
    fig.savefig(grid_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 20-frame EDA grid -> {grid_path}")
    return inspected


def build_yolo_dir(
    target_root: Path,
    split_records: dict[str, list[dict[str, Any]]],
    dataset_name: str,
    dst_w: int,
    dst_h: int,
) -> Path:
    if target_root.exists():
        shutil.rmtree(target_root)
    for split in ("train", "val", "test"):
        (target_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (target_root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for rec in split_records[split]:
            stem = f"{rec['seq']}_{rec['stem']}"
            img = cv2.imread(rec["image_path"])
            if img is None:
                raise RuntimeError(f"Failed to read {rec['image_path']}")
            if img.shape[1] != dst_w or img.shape[0] != dst_h:
                img = cv2.resize(img, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
            dst_img = target_root / "images" / split / f"{stem}.jpg"
            dst_lbl = target_root / "labels" / split / f"{stem}.txt"
            cv2.imwrite(str(dst_img), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            write_yolo_label(dst_lbl, rec["boxes_640"], dst_w, dst_h)

    yaml_text = (
        f"path: {target_root.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 1\n"
        "names:\n"
        "  0: obstacle\n"
    )
    yaml_path = target_root / f"{dataset_name}.yaml"
    yaml_path.write_text(yaml_text, encoding="utf-8")
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare MODD2 12-sequence subset into Split A & B.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw_modd2"))
    parser.add_argument("--ann-dir", type=Path, default=Path("data/modd2_ann/annotations_v2_redone"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/yolo"))
    parser.add_argument("--splits-dir", type=Path, default=Path("splits"))
    parser.add_argument("--eda-dir", type=Path, default=Path("artifacts/eda"))
    parser.add_argument("--dst-width", type=int, default=640)
    parser.add_argument("--dst-height", type=int, default=480)
    parser.add_argument("--min-side-px", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    selection_path = args.raw_dir / "selected_12_seqs.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    train_seqs = selection["train"]
    val_seqs = selection["val"]
    test_seqs = selection["test"]

    all_records: list[dict[str, Any]] = []
    seq_summary: dict[str, dict[str, Any]] = {}
    native_areas: list[float] = []
    resized_areas: list[float] = []
    total_raw_boxes = 0
    total_dropped_sub2px = 0
    corrupt_skipped = 0

    for seq in selection["all_selected"]:
        img_dir = args.raw_dir / "sequences" / seq / "images"
        if not img_dir.is_dir():
            raise FileNotFoundError(f"Missing downloaded sequence images: {img_dir}")
        img_files = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        seq_pos = seq_neg = seq_boxes = seq_dropped = 0
        src_w = src_h = 0

        for img_p in img_files:
            mat_p = args.ann_dir / seq / "ground_truth" / f"{img_p.stem}.mat"
            if not mat_p.exists():
                continue
            img = cv2.imread(str(img_p))
            if img is None:
                corrupt_skipped += 1
                continue
            src_h, src_w = img.shape[:2]
            raw_boxes, _ = parse_modd2_mat(mat_p)
            total_raw_boxes += len(raw_boxes)
            for (x1, y1, x2, y2) in raw_boxes:
                native_areas.append((x2 - x1) * (y2 - y1))

            clean_boxes, dropped = scale_and_clamp_boxes(
                raw_boxes, src_w, src_h, args.dst_width, args.dst_height, min_side_px=args.min_side_px
            )
            total_dropped_sub2px += dropped
            seq_dropped += dropped
            seq_boxes += len(clean_boxes)
            for (x1, y1, x2, y2) in clean_boxes:
                resized_areas.append((x2 - x1) * (y2 - y1))
            if clean_boxes:
                seq_pos += 1
            else:
                seq_neg += 1

            all_records.append(
                {
                    "seq": seq,
                    "outing": seq.split("-")[0],
                    "stem": img_p.stem,
                    "image_path": str(img_p),
                    "src_size": [src_w, src_h],
                    "raw_box_count": len(raw_boxes),
                    "boxes_640": clean_boxes,
                }
            )

        seq_summary[seq] = {
            "outing": seq.split("-")[0],
            "frames": seq_pos + seq_neg,
            "positive_frames": seq_pos,
            "negative_frames": seq_neg,
            "boxes_640": seq_boxes,
            "dropped_sub2px": seq_dropped,
            "native_resolution": [src_w, src_h],
        }
        print(
            f"  {seq} ({seq.split('-')[0]}): frames={seq_pos+seq_neg:3d} "
            f"pos={seq_pos:3d} neg={seq_neg:3d} boxes={seq_boxes:4d} dropped(<2px)={seq_dropped:3d}"
        )

    inspected = save_eda_grid(all_records, args.eda_dir, seed=args.seed, dst_w=args.dst_width, dst_h=args.dst_height)

    # Split B: Honest outing- & sequence-held-out split
    split_b_records = {
        "train": [r for r in all_records if r["seq"] in set(train_seqs)],
        "val": [r for r in all_records if r["seq"] in set(val_seqs)],
        "test": [r for r in all_records if r["seq"] in set(test_seqs)],
    }

    # Split A: Leaky random frame split matching Split B's exact counts
    rng = random.Random(args.seed)
    shuffled = all_records[:]
    rng.shuffle(shuffled)
    n_train = len(split_b_records["train"])
    n_val = len(split_b_records["val"])
    split_a_records = {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }

    args.splits_dir.mkdir(parents=True, exist_ok=True)
    split_a_json = {
        "dataset": "MODD2 (12 left-camera sequences, official ViCoS mirror)",
        "name": "Split A (Random frames — leaky)",
        "description": "Randomly shuffles sampled left-camera frames across train/val/test matching Split B counts. Adjacent frames from the exact same sequence and boat outing leak across splits.",
        "seed": args.seed,
        "frame_step": selection.get("step", 4),
        "counts": {k: len(v) for k, v in split_a_records.items()},
        "positive_counts": {k: sum(1 for r in v if r["boxes_640"]) for k, v in split_a_records.items()},
        "box_counts": {k: sum(len(r["boxes_640"]) for r in v) for k, v in split_a_records.items()},
        "sequences_per_split": {k: sorted({r["seq"] for r in v}) for k, v in split_a_records.items()},
        "frames": {k: [f"{r['seq']}_{r['stem']}" for r in v] for k, v in split_a_records.items()},
    }
    split_b_json = {
        "dataset": "MODD2 (12 left-camera sequences, official ViCoS mirror)",
        "name": "Split B (Whole sequences & held-out outings — honest)",
        "description": "Holds out entire sequences from completely unseen boat outings: train=(kope67, kope71, kope82), val=(kope75), test=(kope81). Zero sequence or outing overlap.",
        "seed": args.seed,
        "frame_step": selection.get("step", 4),
        "sequences": {"train": train_seqs, "val": val_seqs, "test": test_seqs},
        "outings": {
            "train": sorted({s.split("-")[0] for s in train_seqs}),
            "val": sorted({s.split("-")[0] for s in val_seqs}),
            "test": sorted({s.split("-")[0] for s in test_seqs}),
        },
        "counts": {k: len(v) for k, v in split_b_records.items()},
        "positive_counts": {k: sum(1 for r in v if r["boxes_640"]) for k, v in split_b_records.items()},
        "box_counts": {k: sum(len(r["boxes_640"]) for r in v) for k, v in split_b_records.items()},
        "frames": {k: [f"{r['seq']}_{r['stem']}" for r in v] for k, v in split_b_records.items()},
    }
    (args.splits_dir / "split_a.json").write_text(json.dumps(split_a_json, indent=2), encoding="utf-8")
    (args.splits_dir / "split_b.json").write_text(json.dumps(split_b_json, indent=2), encoding="utf-8")

    build_yolo_dir(args.out_dir / "split_a", split_a_records, "split_a", args.dst_width, args.dst_height)
    build_yolo_dir(args.out_dir / "split_b", split_b_records, "split_b", args.dst_width, args.dst_height)

    nat_arr = np.array(native_areas) if native_areas else np.array([0.0])
    res_arr = np.array(resized_areas) if resized_areas else np.array([0.0])
    eda_stats = {
        "dataset_source": "MODD2 (https://box.vicos.si/borja/modd2_dataset/) — used because vision.fe.uni-lj.si (MODD v1.0) timed out",
        "box_format_verified": "[x, y, w, h] top-left + width/height in MATLAB 1278x958 coords",
        "total_sequences": len(selection["all_selected"]),
        "total_frames_sampled": len(all_records),
        "positive_frames": sum(1 for r in all_records if r["boxes_640"]),
        "negative_frames": sum(1 for r in all_records if not r["boxes_640"]),
        "corrupt_images_skipped": corrupt_skipped,
        "total_raw_boxes": total_raw_boxes,
        "total_boxes_kept_at_640x480": len(resized_areas),
        "dropped_sub_2px_boxes": total_dropped_sub2px,
        "min_side_px_filter": args.min_side_px,
        "native_box_area_px": {
            "min": round(float(nat_arr.min()), 1),
            "p10": round(float(np.percentile(nat_arr, 10)), 1),
            "median": round(float(np.median(nat_arr)), 1),
            "mean": round(float(nat_arr.mean()), 1),
            "p90": round(float(np.percentile(nat_arr, 90)), 1),
            "max": round(float(nat_arr.max()), 1),
        },
        "resized_640x480_box_area_px": {
            "min": round(float(res_arr.min()), 1),
            "p10": round(float(np.percentile(res_arr, 10)), 1),
            "median": round(float(np.median(res_arr)), 1),
            "mean": round(float(res_arr.mean()), 1),
            "p90": round(float(np.percentile(res_arr, 90)), 1),
            "max": round(float(res_arr.max()), 1),
            "frac_under_16x16": round(float(np.mean(res_arr < 256)), 3),
            "frac_under_32x32": round(float(np.mean(res_arr < 1024)), 3),
        },
        "sequences": seq_summary,
        "inspected_20_frames": inspected,
    }
    (args.eda_dir / "eda_stats.json").write_text(json.dumps(eda_stats, indent=2), encoding="utf-8")

    print("\n=== MODD2 Prep Complete ===")
    print(f"Split A counts: {split_a_json['counts']} | boxes: {split_a_json['box_counts']}")
    print(f"Split B counts: {split_b_json['counts']} | boxes: {split_b_json['box_counts']}")
    print(f"Raw boxes: {total_raw_boxes} | Kept (>=2px @ 640x480): {len(resized_areas)} | Dropped (<2px): {total_dropped_sub2px}")
    print(f"640x480 boxes <16x16 px: {eda_stats['resized_640x480_box_area_px']['frac_under_16x16']*100:.1f}% | <32x32 px: {eda_stats['resized_640x480_box_area_px']['frac_under_32x32']*100:.1f}%")


if __name__ == "__main__":
    main()
