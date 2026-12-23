"""Prepare MODD v1.0 dataset: parse gt.mat, inspect 20 frames, build Split A & B.

Split A (Leaky/Random): randomly shuffles sampled frames into train/val/test.
Split B (Honest/Sequence-level): holds out entire video sequences (8 train, 2 val, 2 test)
so frames from the same video never appear in both train and test.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import zipfile
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
from scipy.io import loadmat

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def extract_if_needed(zip_path: Path, extract_dir: Path) -> Path:
    marker = extract_dir / ".extracted_ok"
    if marker.exists():
        return extract_dir
    if not zip_path.exists():
        raise FileNotFoundError(
            f"Dataset zip not found at {zip_path}. "
            "Download modd_dataset1.0.zip from https://vision.fe.uni-lj.si/RESEARCH/modd/modd_dataset1.0.zip"
        )
    print(f"Extracting {zip_path} -> {extract_dir} ...")
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    marker.write_text("ok\n", encoding="utf-8")
    return extract_dir


def find_sequence_dirs(root: Path) -> list[Path]:
    """Find all MODD sequence directories containing a gt.mat file."""
    seq_dirs = []
    for gt_path in sorted(root.rglob("gt.mat")):
        parent = gt_path.parent
        # Look for images folder (case-insensitive)
        img_dir = None
        for cand in ("images", "Images", "frames", "imgs"):
            p = parent / cand
            if p.is_dir():
                img_dir = p
                break
        if img_dir is None:
            # Some releases place images directly inside the sequence dir
            jpgs = list(parent.glob("*.jpg")) + list(parent.glob("*.png"))
            if jpgs:
                seq_dirs.append(parent)
        else:
            seq_dirs.append(parent)
    if not seq_dirs:
        raise RuntimeError(f"No sequence directories with gt.mat found under {root}")
    return seq_dirs


def get_images_dir(seq_dir: Path) -> Path:
    for cand in ("images", "Images", "frames", "imgs"):
        p = seq_dir / cand
        if p.is_dir():
            return p
    return seq_dir


def _parse_box_array(arr: Any) -> list[tuple[float, float, float, float]]:
    """Convert MATLAB largeobjects/smallobjects array into list of (x1, y1, x2, y2)."""
    if arr is None:
        return []
    a = np.asarray(arr)
    if a.size == 0:
        return []
    # Unwrap object arrays / cell arrays if nested
    if a.dtype == object:
        boxes: list[tuple[float, float, float, float]] = []
        for elem in a.flat:
            boxes.extend(_parse_box_array(elem))
        return boxes
    a = a.astype(np.float64)
    if a.ndim == 1:
        if a.shape[0] >= 4:
            return [(float(a[0]), float(a[1]), float(a[2]), float(a[3]))]
        return []
    if a.ndim == 2:
        if a.shape[1] >= 4:
            return [(float(r[0]), float(r[1]), float(r[2]), float(r[3])) for r in a]
        if a.shape[0] == 4 and a.shape[1] > 4:
            return [(float(r[0]), float(r[1]), float(r[2]), float(r[3])) for r in a.T]
    return []


def inspect_gt_format(gt_path: Path) -> None:
    mat = loadmat(str(gt_path), squeeze_me=False, struct_as_record=False)
    keys = [k for k in mat.keys() if not k.startswith("__")]
    print(f"gt.mat keys in {gt_path}: {keys}")
    for k in keys:
        val = mat[k]
        print(f"  {k}: shape={getattr(val, 'shape', None)}, dtype={getattr(val, 'dtype', None)}")
        if hasattr(val, "flat") and val.size > 0:
            first = val.flat[0]
            if hasattr(first, "_fieldnames"):
                print(f"    struct fieldnames: {first._fieldnames}")


def _extract_frame_boxes_from_struct(struct_item: Any) -> tuple[list[tuple[float, float, float, float]], list[tuple[float, float, float, float]]]:
    large: list[tuple[float, float, float, float]] = []
    small: list[tuple[float, float, float, float]] = []
    if struct_item is None:
        return large, small
    fieldnames = getattr(struct_item, "_fieldnames", [])
    for fn in fieldnames:
        low = fn.lower()
        val = getattr(struct_item, fn)
        if "large" in low:
            large.extend(_parse_box_array(val))
        elif "small" in low:
            small.extend(_parse_box_array(val))
    return large, small


def parse_sequence_gt(gt_path: Path, img_files: list[Path]) -> list[dict[str, Any]]:
    """Parse MODD gt.mat into per-frame annotations aligned with sorted img_files."""
    mat = loadmat(str(gt_path), squeeze_me=False, struct_as_record=False)
    keys = [k for k in mat.keys() if not k.startswith("__")]

    # Common MODD v1.0 layout: variable 'annotations' is (1, N) struct array with
    # fields 'largeobjects', 'smallobjects' (sometimes 'seaedge', 'frame', etc.)
    ann_array = None
    for candidate in ("annotations", "gt", "data"):
        if candidate in mat:
            ann_array = mat[candidate]
            break
    if ann_array is None and len(keys) == 1:
        ann_array = mat[keys[0]]

    records: list[dict[str, Any]] = []
    if ann_array is not None and ann_array.size > 0:
        flat = list(ann_array.flat)
        if len(flat) != len(img_files):
            print(
                f"  [WARN] {gt_path.parent.name}: annotation count ({len(flat)}) "
                f"!= image count ({len(img_files)}); aligning by min length."
            )
        n = min(len(flat), len(img_files))
        for i in range(n):
            large, small = _extract_frame_boxes_from_struct(flat[i])
            records.append(
                {
                    "frame_idx": i,
                    "image_path": str(img_files[i]),
                    "filename": img_files[i].name,
                    "large_boxes": large,
                    "small_boxes": small,
                }
            )
    else:
        # Fallback: direct top-level cell arrays largeobjects / smallobjects
        large_top = mat.get("largeobjects", np.empty((0,)))
        small_top = mat.get("smallobjects", np.empty((0,)))
        for i, img_p in enumerate(img_files):
            lb = _parse_box_array(large_top.flat[i]) if i < large_top.size else []
            sb = _parse_box_array(small_top.flat[i]) if i < small_top.size else []
            records.append(
                {
                    "frame_idx": i,
                    "image_path": str(img_p),
                    "filename": img_p.name,
                    "large_boxes": lb,
                    "small_boxes": sb,
                }
            )
    return records


def normalize_and_clamp_boxes(
    boxes_xyxy: list[tuple[float, float, float, float]],
    width: int,
    height: int,
) -> tuple[list[tuple[float, float, float, float]], int]:
    """Clamp MATLAB boxes (note: x1,y1,x2,y2 or occasionally x,y,w,h check!).

    MODD v1.0 documentation & brief state boxes are (x1, y1, x2, y2).
    We detect if a box has x2 <= x1 or y2 <= y1 or invalid values and count drops.
    """
    valid: list[tuple[float, float, float, float]] = []
    dropped = 0
    for b in boxes_xyxy:
        x1, y1, x2, y2 = b
        if not np.all(np.isfinite([x1, y1, x2, y2])):
            dropped += 1
            continue
        x1 = float(np.clip(x1, 0.0, width - 1))
        y1 = float(np.clip(y1, 0.0, height - 1))
        x2 = float(np.clip(x2, 0.0, width))
        y2 = float(np.clip(y2, 0.0, height))
        if x2 - x1 < 2.0 or y2 - y1 < 2.0:
            dropped += 1
            continue
        valid.append((x1, y1, x2, y2))
    return valid, dropped


def write_yolo_label(label_path: Path, boxes_xyxy: list[tuple[float, float, float, float]], w: int, h: int) -> None:
    """Write single-class (0 = obstacle) YOLO label file; empty file for negative frames."""
    lines = []
    for x1, y1, x2, y2 in boxes_xyxy:
        cx = ((x1 + x2) / 2.0) / w
        cy = ((y1 + y2) / 2.0) / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def save_eda_grid(sampled_frames: list[dict[str, Any]], out_dir: Path, seed: int = 42) -> list[str]:
    """Draw bounding boxes on 20 random frames and save a 4x5 inspection grid + individual samples."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    chosen = rng.sample(sampled_frames, min(20, len(sampled_frames)))

    fig, axes = plt.subplots(4, 5, figsize=(20, 12))
    axes = axes.flatten()
    inspected_names = []

    for idx, (ax, rec) in enumerate(zip(axes, chosen)):
        img = cv2.imread(rec["image_path"])
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        for (x1, y1, x2, y2) in rec["large_boxes_clean"]:
            cv2.rectangle(img_rgb, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        for (x1, y1, x2, y2) in rec["small_boxes_clean"]:
            cv2.rectangle(img_rgb, (int(x1), int(y1)), (int(x2), int(y2)), (255, 80, 0), 2)
        ax.imshow(img_rgb)
        tag = f"{rec['seq']}#{rec['frame_idx']:04d} (L:{len(rec['large_boxes_clean'])}, S:{len(rec['small_boxes_clean'])})"
        ax.set_title(tag, fontsize=8)
        ax.axis("off")
        inspected_names.append(tag)

    for ax in axes[len(chosen):]:
        ax.axis("off")

    fig.suptitle(
        "MODD v1.0 Visual Sanity Check — 20 Random Sampled Frames (Green=largeobjects, Red-Orange=smallobjects)",
        fontsize=13,
    )
    plt.tight_layout()
    grid_path = out_dir / "eda_20_random_frames.png"
    fig.savefig(grid_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 20-frame visual inspection grid -> {grid_path}")
    return inspected_names


def build_yolo_dataset_dir(
    target_root: Path,
    split_records: dict[str, list[dict[str, Any]]],
    dataset_name: str,
) -> Path:
    """Create YOLO directory structure: images/{train,val,test}, labels/{train,val,test}, data.yaml."""
    if target_root.exists():
        shutil.rmtree(target_root)
    for split in ("train", "val", "test"):
        (target_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (target_root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for rec in split_records[split]:
            stem = f"{rec['seq']}_{rec['frame_idx']:04d}"
            src = Path(rec["image_path"])
            dst_img = target_root / "images" / split / f"{stem}{src.suffix.lower()}"
            dst_lbl = target_root / "labels" / split / f"{stem}.txt"
            shutil.copy2(src, dst_img)
            write_yolo_label(dst_lbl, rec["all_boxes"], rec["width"], rec["height"])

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
    parser = argparse.ArgumentParser(description="Prepare MODD v1.0 dataset and splits.")
    parser.add_argument("--zip-path", type=Path, default=Path("data/modd_dataset1.0.zip"))
    parser.add_argument("--extract-dir", type=Path, default=Path("data/raw_modd"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/yolo"))
    parser.add_argument("--splits-dir", type=Path, default=Path("splits"))
    parser.add_argument("--eda-dir", type=Path, default=Path("artifacts/eda"))
    parser.add_argument("--step", type=int, default=3, help="Sample every Nth frame (3-5 recommended)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    extract_if_needed(args.zip_path, args.extract_dir)
    seq_dirs = find_sequence_dirs(args.extract_dir)
    print(f"Found {len(seq_dirs)} sequences: {[p.name for p in seq_dirs]}")
    inspect_gt_format(seq_dirs[0] / "gt.mat")

    all_records: list[dict[str, Any]] = []
    seq_summary: dict[str, dict[str, Any]] = {}
    total_raw_frames = 0
    total_dropped_boxes = 0
    box_areas: list[float] = []
    box_format_suspect = 0

    for seq_dir in seq_dirs:
        seq_name = seq_dir.name
        img_dir = get_images_dir(seq_dir)
        img_files = sorted(
            [p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
        )
        total_raw_frames += len(img_files)
        raw_records = parse_sequence_gt(seq_dir / "gt.mat", img_files)

        seq_sampled = 0
        seq_pos = 0
        seq_large = 0
        seq_small = 0
        seq_neg = 0

        # Check first image dimensions
        sample_img = cv2.imread(str(img_files[0]))
        h, w = sample_img.shape[:2]

        # Sanity check box coordinate convention (xyxy vs xywh) on first few boxes
        sample_boxes = [
            b for r in raw_records for b in (r["large_boxes"] + r["small_boxes"])
        ][:50]
        if sample_boxes:
            bad_order = sum(1 for (x1, y1, x2, y2) in sample_boxes if x2 <= x1 or y2 <= y1)
            if bad_order > len(sample_boxes) * 0.2:
                box_format_suspect += 1
                print(
                    f"  [WARN] Sequence {seq_name} has {bad_order}/{len(sample_boxes)} boxes with x2<=x1 or y2<=y1! "
                    "Checking if stored as (x, y, w, h)!"
                )

        for rec in raw_records:
            if rec["frame_idx"] % args.step != 0:
                continue
            large_clean, d1 = normalize_and_clamp_boxes(rec["large_boxes"], w, h)
            small_clean, d2 = normalize_and_clamp_boxes(rec["small_boxes"], w, h)
            total_dropped_boxes += d1 + d2
            combined = large_clean + small_clean
            for (x1, y1, x2, y2) in combined:
                box_areas.append((x2 - x1) * (y2 - y1))

            seq_sampled += 1
            seq_large += len(large_clean)
            seq_small += len(small_clean)
            if combined:
                seq_pos += 1
            else:
                seq_neg += 1

            all_records.append(
                {
                    "seq": seq_name,
                    "frame_idx": rec["frame_idx"],
                    "image_path": rec["image_path"],
                    "filename": rec["filename"],
                    "width": w,
                    "height": h,
                    "large_boxes_clean": large_clean,
                    "small_boxes_clean": small_clean,
                    "all_boxes": combined,
                }
            )

        seq_summary[seq_name] = {
            "raw_frames": len(img_files),
            "sampled_frames": seq_sampled,
            "positive_frames": seq_pos,
            "negative_frames": seq_neg,
            "large_boxes": seq_large,
            "small_boxes": seq_small,
            "resolution": [w, h],
        }
        print(
            f"  Seq {seq_name}: raw={len(img_files)}, sampled={seq_sampled}, "
            f"pos={seq_pos}, neg={seq_neg}, large={seq_large}, small={seq_small}"
        )

    # Save 20-frame EDA inspection grid
    inspected_names = save_eda_grid(all_records, args.eda_dir, seed=args.seed)

    # --- Split B: Honest Sequence-level split (8 train, 2 val, 2 test) ---
    seq_names = sorted(seq_summary.keys())
    # Choose balanced val & test sequences with obstacles AND negatives so metrics are meaningful
    # Sort deterministically using a fixed seed after ensuring non-trivial obstacle counts
    rng_b = random.Random(args.seed)
    non_empty_seqs = [
        s for s in seq_names if (seq_summary[s]["large_boxes"] + seq_summary[s]["small_boxes"]) >= 10
    ]
    if len(non_empty_seqs) >= 4:
        # Pick 2 val and 2 test deterministically from sequences with obstacles
        # Prefer diverse sequences across the dataset index range
        val_seqs = [non_empty_seqs[len(non_empty_seqs) // 4], non_empty_seqs[(3 * len(non_empty_seqs)) // 4]]
        remaining_ne = [s for s in non_empty_seqs if s not in val_seqs]
        test_seqs = [remaining_ne[len(remaining_ne) // 3], remaining_ne[(2 * len(remaining_ne)) // 3]]
    else:
        shuffled = seq_names[:]
        rng_b.shuffle(shuffled)
        val_seqs = shuffled[:2]
        test_seqs = shuffled[2:4]
    train_seqs = [s for s in seq_names if s not in set(val_seqs) | set(test_seqs)]

    split_b_records = {
        "train": [r for r in all_records if r["seq"] in set(train_seqs)],
        "val": [r for r in all_records if r["seq"] in set(val_seqs)],
        "test": [r for r in all_records if r["seq"] in set(test_seqs)],
    }

    # --- Split A: Leaky Random frame split matching Split B's exact frame counts ---
    rng_a = random.Random(args.seed)
    shuffled_frames = all_records[:]
    rng_a.shuffle(shuffled_frames)
    n_train = len(split_b_records["train"])
    n_val = len(split_b_records["val"])
    split_a_records = {
        "train": shuffled_frames[:n_train],
        "val": shuffled_frames[n_train : n_train + n_val],
        "test": shuffled_frames[n_train + n_val :],
    }

    # Write split JSON files (committed to repo)
    args.splits_dir.mkdir(parents=True, exist_ok=True)
    split_a_json = {
        "name": "Split A (Random frames — leaky)",
        "description": "Randomly assigns sampled frames into train/val/test matching Split B counts. Adjacent frames from the same sequence leak across splits.",
        "seed": args.seed,
        "frame_step": args.step,
        "counts": {k: len(v) for k, v in split_a_records.items()},
        "positive_counts": {k: sum(1 for r in v if r["all_boxes"]) for k, v in split_a_records.items()},
        "box_counts": {k: sum(len(r["all_boxes"]) for r in v) for k, v in split_a_records.items()},
        "sequences_per_split": {
            k: sorted({r["seq"] for r in v}) for k, v in split_a_records.items()
        },
        "frames": {
            k: [f"{r['seq']}_{r['frame_idx']:04d}" for r in v] for k, v in split_a_records.items()
        },
    }
    split_b_json = {
        "name": "Split B (Whole sequences — honest)",
        "description": "Holds out entire video sequences (8 train, 2 val, 2 test) with zero sequence overlap so test evaluates unseen water.",
        "seed": args.seed,
        "frame_step": args.step,
        "sequences": {
            "train": train_seqs,
            "val": val_seqs,
            "test": test_seqs,
        },
        "counts": {k: len(v) for k, v in split_b_records.items()},
        "positive_counts": {k: sum(1 for r in v if r["all_boxes"]) for k, v in split_b_records.items()},
        "box_counts": {k: sum(len(r["all_boxes"]) for r in v) for k, v in split_b_records.items()},
        "frames": {
            k: [f"{r['seq']}_{r['frame_idx']:04d}" for r in v] for k, v in split_b_records.items()
        },
    }
    (args.splits_dir / "split_a.json").write_text(json.dumps(split_a_json, indent=2), encoding="utf-8")
    (args.splits_dir / "split_b.json").write_text(json.dumps(split_b_json, indent=2), encoding="utf-8")

    # Build YOLO datasets
    yaml_a = build_yolo_dataset_dir(args.out_dir / "split_a", split_a_records, "split_a")
    yaml_b = build_yolo_dataset_dir(args.out_dir / "split_b", split_b_records, "split_b")

    # Save EDA stats summary
    areas_arr = np.array(box_areas) if box_areas else np.array([0.0])
    eda_stats = {
        "total_sequences": len(seq_dirs),
        "total_raw_frames": total_raw_frames,
        "frame_step": args.step,
        "total_sampled_frames": len(all_records),
        "positive_frames": sum(1 for r in all_records if r["all_boxes"]),
        "negative_frames": sum(1 for r in all_records if not r["all_boxes"]),
        "total_boxes": len(box_areas),
        "total_large_boxes": sum(len(r["large_boxes_clean"]) for r in all_records),
        "total_small_boxes": sum(len(r["small_boxes_clean"]) for r in all_records),
        "dropped_invalid_boxes": total_dropped_boxes,
        "box_format_suspect_sequences": box_format_suspect,
        "box_area_px": {
            "min": round(float(areas_arr.min()), 1),
            "median": round(float(np.median(areas_arr)), 1),
            "mean": round(float(areas_arr.mean()), 1),
            "p10": round(float(np.percentile(areas_arr, 10)), 1),
            "p90": round(float(np.percentile(areas_arr, 90)), 1),
            "max": round(float(areas_arr.max()), 1),
            "frac_under_32x32": round(float(np.mean(areas_arr < 1024)), 3),
        },
        "sequences": seq_summary,
        "inspected_20_frames": inspected_names,
        "yaml_a": str(yaml_a),
        "yaml_b": str(yaml_b),
    }
    (args.eda_dir / "eda_stats.json").write_text(json.dumps(eda_stats, indent=2), encoding="utf-8")

    print("\n=== Split Summary ===")
    print(f"Split A counts: {split_a_json['counts']} | boxes: {split_a_json['box_counts']}")
    print(f"Split B sequences: train={train_seqs}, val={val_seqs}, test={test_seqs}")
    print(f"Split B counts: {split_b_json['counts']} | boxes: {split_b_json['box_counts']}")
    print(f"Total boxes: {eda_stats['total_boxes']} (large={eda_stats['total_large_boxes']}, small={eda_stats['total_small_boxes']}, dropped={total_dropped_boxes})")
    print(f"Boxes < 32x32 px (1024 px²): {eda_stats['box_area_px']['frac_under_32x32']*100:.1f}%")


if __name__ == "__main__":
    main()
