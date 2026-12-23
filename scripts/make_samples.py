"""Create small, shareable demo sample inputs in samples/ from the Split B test set."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate demo sample images and short clip from Split B test.")
    parser.add_argument("--test-dir", type=Path, default=Path("data/yolo/split_b"))
    parser.add_argument("--out-dir", type=Path, default=Path("samples"))
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--clip-frames", type=int, default=48, help="48 frames @ 8fps = 6s clip")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = args.test_dir / "images" / "test"
    lbl_dir = args.test_dir / "labels" / "test"
    imgs = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    if not imgs:
        raise FileNotFoundError(f"No test images found in {img_dir}")

    # Pick one negative/open-water frame and one obstacle-rich frame
    neg_candidates = []
    pos_candidates = []
    for p in imgs:
        lbl = lbl_dir / f"{p.stem}.txt"
        lines = [l for l in lbl.read_text(encoding="utf-8").splitlines() if l.strip()] if lbl.exists() else []
        if len(lines) == 0:
            neg_candidates.append(p)
        else:
            pos_candidates.append((len(lines), p))

    sample_1_src = neg_candidates[len(neg_candidates) // 2] if neg_candidates else imgs[0]
    pos_candidates.sort(key=lambda x: x[0], reverse=True)
    sample_2_src = pos_candidates[min(5, len(pos_candidates) - 1)][1] if pos_candidates else imgs[-1]

    for src, dst_name in ((sample_1_src, "sample_1.jpg"), (sample_2_src, "sample_2.jpg")):
        img = cv2.imread(str(src))
        cv2.imwrite(str(args.out_dir / dst_name), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"Saved {dst_name} from {src.name}")

    # Build a short MP4 clip (~6s) from consecutive sampled frames of the richest test sequence
    seq_groups: dict[str, list[Path]] = {}
    for p in imgs:
        seq = p.stem.rsplit("_", 1)[0]
        seq_groups.setdefault(seq, []).append(p)
    best_seq = max(seq_groups.keys(), key=lambda s: len(seq_groups[s]))
    clip_srcs = sorted(seq_groups[best_seq])[: args.clip_frames]

    first = cv2.imread(str(clip_srcs[0]))
    h, w = first.shape[:2]
    out_clip = args.out_dir / "sample_clip.mp4"
    writer = cv2.VideoWriter(str(out_clip), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
    for p in clip_srcs:
        writer.write(cv2.imread(str(p)))
    writer.release()
    size_mb = out_clip.stat().st_size / (1024 * 1024)
    print(f"Saved {out_clip.name} ({len(clip_srcs)} frames @ {args.fps}fps = {len(clip_srcs)/args.fps:.1f}s, {size_mb:.2f} MB) from seq {best_seq}")


if __name__ == "__main__":
    main()
