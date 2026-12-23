"""Download sampled left-camera frames for 12 diverse MODD2 sequences via HTTP Range requests.

Because vision.fe.uni-lj.si (MODD v1.0) was unreachable at build time, we use the
official ViCoS Lab successor dataset MODD2 (https://box.vicos.si/borja/modd2_dataset/).
Reading the remote ZIP64 central directory lets us fetch only the left-camera frames
we need (~150-220 MB) instead of the entire 5.65 GB stereo archive, eliminating both
bandwidth waste and left/right stereo-pair leakage.
"""

from __future__ import annotations

import argparse
import json
import struct
import threading
import time
import urllib.request
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat

ZIP_URL = "https://box.vicos.si/borja/modd2_dataset/MODD2_video_data.zip"


def http_range(url: str, start: int, end: int, retries: int = 4) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            time.sleep(1.0 + attempt)
    raise RuntimeError(f"Range request {start}-{end} failed after {retries} attempts: {last_err}")


def get_content_length(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return int(resp.headers["Content-Length"])


def read_central_directory(url: str) -> dict[str, dict[str, Any]]:
    total_size = get_content_length(url)
    tail_len = min(total_size, 1024 * 1024)
    tail = http_range(url, total_size - tail_len, total_size - 1)

    eocd_pos = tail.rfind(b"PK\x05\x06")
    if eocd_pos < 0:
        raise RuntimeError("EOCD not found")
    _, _, _, n_entries, cd_size, cd_offset, _ = struct.unpack_from("<HHHHIIH", tail, eocd_pos + 4)

    if cd_offset == 0xFFFFFFFF or cd_size == 0xFFFFFFFF or n_entries == 0xFFFF:
        loc_pos = tail.rfind(b"PK\x06\x07", 0, eocd_pos)
        _, z64_offset, _ = struct.unpack_from("<IQI", tail, loc_pos + 4)
        z64_hdr = http_range(url, z64_offset, z64_offset + 55)
        _, _, _, _, _, _, n_entries, cd_size, cd_offset = struct.unpack_from("<QHHIIQQQQ", z64_hdr, 4)

    cd_data = http_range(url, cd_offset, cd_offset + cd_size - 1)
    entries: dict[str, dict[str, Any]] = {}
    pos = 0
    while pos < len(cd_data):
        if cd_data[pos : pos + 4] != b"PK\x01\x02":
            break
        (
            _, _, _, method, _, _, _,
            comp_size, uncomp_size, fname_len, extra_len, comment_len,
            _, _, _, rel_offset,
        ) = struct.unpack_from("<HHHHHHIIIHHHHHII", cd_data, pos + 4)
        pos += 46
        fname = cd_data[pos : pos + fname_len].decode("utf-8", "replace")
        pos += fname_len
        extra = cd_data[pos : pos + extra_len]
        pos += extra_len + comment_len

        epos = 0
        while epos + 4 <= len(extra):
            eid, esz = struct.unpack_from("<HH", extra, epos)
            epos += 4
            edata = extra[epos : epos + esz]
            epos += esz
            if eid == 0x0001:
                off = 0
                if uncomp_size == 0xFFFFFFFF and off + 8 <= len(edata):
                    uncomp_size = struct.unpack_from("<Q", edata, off)[0]
                    off += 8
                if comp_size == 0xFFFFFFFF and off + 8 <= len(edata):
                    comp_size = struct.unpack_from("<Q", edata, off)[0]
                    off += 8
                if rel_offset == 0xFFFFFFFF and off + 8 <= len(edata):
                    rel_offset = struct.unpack_from("<Q", edata, off)[0]
                    off += 8

        entries[fname] = {
            "name": fname,
            "method": method,
            "comp_size": comp_size,
            "uncomp_size": uncomp_size,
            "rel_offset": rel_offset,
        }
    return entries


def extract_remote_entry(url: str, entry: dict[str, Any], out_path: Path) -> int:
    if out_path.exists() and out_path.stat().st_size == entry["uncomp_size"]:
        return 0
    # Fetch local file header (30 bytes) + generous margin for fname+extra + compressed data
    start = entry["rel_offset"]
    # Local header can have slightly different extra field length; fetch extra 256 bytes safely
    fetch_end = start + 30 + len(entry["name"].encode("utf-8")) + 256 + entry["comp_size"] - 1
    buf = http_range(url, start, fetch_end)
    if buf[:4] != b"PK\x03\x04":
        raise RuntimeError(f"Bad local header for {entry['name']}")
    fname_len, extra_len = struct.unpack_from("<HH", buf, 26)
    data_start = 30 + fname_len + extra_len
    comp_bytes = buf[data_start : data_start + entry["comp_size"]]
    if len(comp_bytes) < entry["comp_size"]:
        # Refetch exact remaining bytes if extra field was unusually large
        rem_start = start + data_start + len(comp_bytes)
        rem_end = start + data_start + entry["comp_size"] - 1
        comp_bytes += http_range(url, rem_start, rem_end)

    if entry["method"] == 0:
        raw = comp_bytes
    elif entry["method"] == 8:
        raw = zlib.decompress(comp_bytes, -15)
    else:
        raise RuntimeError(f"Unsupported compression method {entry['method']} for {entry['name']}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw)
    return len(comp_bytes)


def _count_boxes_in_mat(mat_path: Path) -> tuple[int, int, list[str]]:
    mat = loadmat(str(mat_path), squeeze_me=False, struct_as_record=False)
    keys = [k for k in mat.keys() if not k.startswith("__")]
    large = 0
    small = 0
    for k in keys:
        v = mat[k]
        if v.size == 0:
            continue
        # MODD2 per-frame .mat typically has variable 'annotations' struct with
        # fields 'obstacles' (Nx4 or struct with large/small) or 'largeobjects'/'smallobjects'
        item = v.flat[0]
        if hasattr(item, "_fieldnames"):
            for fn in item._fieldnames:
                low = fn.lower()
                fv = getattr(item, fn)
                if "obstacle" in low or "large" in low or "small" in low:
                    arr = np.asarray(fv)
                    if arr.size == 0:
                        continue
                    if arr.dtype == object:
                        cnt = sum(1 for x in arr.flat if np.asarray(x).size >= 4)
                    elif arr.ndim == 2 and arr.shape[1] >= 4:
                        cnt = arr.shape[0]
                    elif arr.ndim == 1 and arr.shape[0] >= 4:
                        cnt = 1
                    else:
                        cnt = 0
                    if "small" in low:
                        small += cnt
                    else:
                        large += cnt
    return large, small, keys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ann-dir", type=Path, default=Path("data/modd2_ann/annotations_v2_redone"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw_modd2"))
    parser.add_argument("--step", type=int, default=4, help="Download every Nth left-camera frame")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    # Inspect one mat file in detail first
    seq_dirs = sorted([p for p in args.ann_dir.iterdir() if p.is_dir()])
    sample_mats = sorted((seq_dirs[0] / "ground_truth").glob("*.mat"))
    m0 = loadmat(str(sample_mats[0]), squeeze_me=False, struct_as_record=False)
    print("=== Sample MODD2 .mat schema ===")
    for k in m0:
        if k.startswith("__"):
            continue
        v = m0[k]
        print(f"  key='{k}' shape={getattr(v, 'shape', None)} dtype={getattr(v, 'dtype', None)}")
        if v.size > 0 and hasattr(v.flat[0], "_fieldnames"):
            print(f"    fieldnames: {v.flat[0]._fieldnames}")
            for fn in v.flat[0]._fieldnames:
                fv = getattr(v.flat[0], fn)
                print(f"      {fn}: type={type(fv).__name__}, shape={getattr(fv, 'shape', None)}")

    # Pick 12 sequences spanning ALL 5 boat outings (kope67, kope71, kope75, kope81, kope82)
    # Count obstacles quickly using every 10th mat file to select rich, diverse sequences
    print("\nScanning 28 sequences' obstacle density (sampling every 10th .mat)...")
    seq_info: dict[str, dict[str, Any]] = {}
    for sd in seq_dirs:
        mats = sorted((sd / "ground_truth").glob("*.mat"))
        l_tot = s_tot = pos = 0
        for mp in mats[::10]:
            l, s, _ = _count_boxes_in_mat(mp)
            l_tot += l
            s_tot += s
            if (l + s) > 0:
                pos += 1
        outing = sd.name.split("-")[0]
        seq_info[sd.name] = {
            "outing": outing,
            "frames": len(mats),
            "sampled_checked": len(mats[::10]),
            "pos_sampled": pos,
            "large_est": l_tot,
            "small_est": s_tot,
        }
        print(
            f"  {sd.name} ({outing}): frames={len(mats):3d} | "
            f"pos={pos:2d}/{len(mats[::10]):2d} | large~{l_tot:3d} small~{s_tot:3d}"
        )

    # Save full scan metadata
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "seq_scan.json").write_text(json.dumps(seq_info, indent=2), encoding="utf-8")

    # Select 12 sequences covering all 5 outings cleanly:
    # Outings:
    #   train (8 seqs): kope67 (4 seqs), kope71 (2 seqs), kope82 (2 seqs)
    #   val   (2 seqs): kope75 (2 seqs)  <- completely held-out outing!
    #   test  (2 seqs): kope81 (2 seqs)  <- completely held-out outing!
    def top_k(outing: str, k: int) -> list[str]:
        cands = [s for s, info in seq_info.items() if info["outing"] == outing]
        # Prefer sequences with obstacles AND reasonable length (not >700 frames)
        cands.sort(
            key=lambda s: (
                seq_info[s]["pos_sampled"] > 0,
                min(seq_info[s]["large_est"] + seq_info[s]["small_est"], 80),
                -abs(seq_info[s]["frames"] - 400),
            ),
            reverse=True,
        )
        return sorted(cands[:k])

    train_seqs = top_k("kope67", 4) + top_k("kope71", 2) + top_k("kope82", 2)
    val_seqs = top_k("kope75", 2)
    test_seqs = top_k("kope81", 2)
    selected = sorted(train_seqs + val_seqs + test_seqs)

    selection = {
        "train": train_seqs,
        "val": val_seqs,
        "test": test_seqs,
        "all_selected": selected,
        "step": args.step,
    }
    (args.out_dir / "selected_12_seqs.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(f"\nSelected 12 sequences (zero outing overlap across train/val/test!):")
    print(f"  Train (8): {train_seqs}")
    print(f"  Val   (2): {val_seqs}")
    print(f"  Test  (2): {test_seqs}")

    print("\nReading remote ZIP64 central directory...")
    entries = read_central_directory(ZIP_URL)

    # Match left-camera frames for each selected sequence
    to_download: list[tuple[dict[str, Any], Path]] = []
    est_bytes = 0
    for seq in selected:
        mats = sorted((args.ann_dir / seq / "ground_truth").glob("*.mat"))
        for idx, mp in enumerate(mats):
            if idx % args.step != 0:
                continue
            stem = mp.stem  # e.g., 00004500L
            # Find matching image entry in remote zip
            matched_entry = None
            for ext in (".jpg", ".png", ".jpeg"):
                for sub in ("frames", "frames_rectified", "images", ""):
                    cand = f"video_data/{seq}/{sub}/{stem}{ext}" if sub else f"video_data/{seq}/{stem}{ext}"
                    if cand in entries:
                        matched_entry = entries[cand]
                        break
                if matched_entry:
                    break
            if matched_entry is None:
                # Fallback substring search once
                prefix = f"video_data/{seq}/"
                for name, e in entries.items():
                    if name.startswith(prefix) and Path(name).stem == stem and Path(name).suffix.lower() in {".jpg", ".png", ".jpeg"}:
                        matched_entry = e
                        break
            if matched_entry is not None:
                out_p = args.out_dir / "sequences" / seq / "images" / Path(matched_entry["name"]).name
                to_download.append((matched_entry, out_p))
                if not out_p.exists():
                    est_bytes += matched_entry["comp_size"]

    print(f"Scheduled {len(to_download)} left-camera frames (~{est_bytes / (1024**2):.1f} MB compressed to download)...")
    if not to_download:
        # Print sample entry names for debugging
        sample_names = [n for n in entries if selected[0] in n][:10]
        raise RuntimeError(f"Could not match any frames! Sample zip names for {selected[0]}: {sample_names}")

    lock = threading.Lock()
    done = 0
    downloaded_bytes = 0
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        futs = [ex.submit(extract_remote_entry, ZIP_URL, e, out_p) for e, out_p in to_download]
        for fut in as_completed(futs):
            b = fut.result()
            with lock:
                done += 1
                downloaded_bytes += b
                if done % 100 == 0 or done == len(to_download):
                    dt = time.time() - t0
                    rate = (downloaded_bytes / (1024 * 1024)) / max(dt, 0.1)
                    print(f"  [{done}/{len(to_download)}] {downloaded_bytes/(1024**2):.1f} MB ({rate:.2f} MB/s)")

    print("Done downloading MODD2 12-sequence left-camera subset!")


if __name__ == "__main__":
    main()
