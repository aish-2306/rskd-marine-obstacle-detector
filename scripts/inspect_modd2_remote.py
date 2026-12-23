"""Inspect MODD2_video_data.zip central directory over HTTP Range requests and selectively download left-camera frames for 12 diverse sequences."""

from __future__ import annotations

import argparse
import io
import os
import struct
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

ZIP_URL = "https://box.vicos.si/borja/modd2_dataset/MODD2_video_data.zip"


def http_range(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def get_content_length(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return int(resp.headers["Content-Length"])


def read_central_directory(url: str) -> list[dict]:
    """Parse ZIP/ZIP64 central directory from the tail of a remote zip via Range requests."""
    total_size = get_content_length(url)
    print(f"Remote zip size: {total_size / (1024**3):.2f} GB ({total_size} bytes)")
    tail_len = min(total_size, 1024 * 1024)  # 1 MB tail
    tail = http_range(url, total_size - tail_len, total_size - 1)

    # Find End of Central Directory (EOCD)
    eocd_sig = b"PK\x05\x06"
    eocd_pos = tail.rfind(eocd_sig)
    if eocd_pos < 0:
        raise RuntimeError("Could not find ZIP EOCD signature in tail.")

    disk, cd_disk, n_disk, n_entries, cd_size, cd_offset, comment_len = struct.unpack_from(
        "<HHHHIIH", tail, eocd_pos + 4
    )

    # Check for ZIP64 EOCD locator
    if cd_offset == 0xFFFFFFFF or cd_size == 0xFFFFFFFF or n_entries == 0xFFFF:
        loc_sig = b"PK\x06\x07"
        loc_pos = tail.rfind(loc_sig, 0, eocd_pos)
        if loc_pos < 0:
            raise RuntimeError("ZIP64 indicator present but ZIP64 locator not found.")
        _, z64_offset, _ = struct.unpack_from("<IQI", tail, loc_pos + 4)
        z64_hdr = http_range(url, z64_offset, z64_offset + 55)
        sig = z64_hdr[:4]
        if sig != b"PK\x06\x06":
            raise RuntimeError("Invalid ZIP64 EOCD record.")
        # <QHHIIQQQQ
        _, _, _, _, _, _, n_entries, cd_size, cd_offset = struct.unpack_from("<QHHIIQQQQ", z64_hdr, 4)

    print(f"Central directory: {n_entries} entries, size={cd_size / (1024**2):.2f} MB, offset={cd_offset}")
    cd_data = http_range(url, cd_offset, cd_offset + cd_size - 1)

    entries = []
    pos = 0
    while pos < len(cd_data):
        if cd_data[pos : pos + 4] != b"PK\x01\x02":
            break
        (
            ver_made, ver_need, flags, method, mod_time, mod_date,
            crc, comp_size, uncomp_size, fname_len, extra_len, comment_len,
            disk_start, int_attr, ext_attr, rel_offset,
        ) = struct.unpack_from("<HHHHHHIIIHHHHHII", cd_data, pos + 4)
        pos += 46
        fname = cd_data[pos : pos + fname_len].decode("utf-8", "replace")
        pos += fname_len
        extra = cd_data[pos : pos + extra_len]
        pos += extra_len + comment_len

        # Parse ZIP64 extra field if needed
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

        entries.append(
            {
                "name": fname,
                "method": method,
                "comp_size": comp_size,
                "uncomp_size": uncomp_size,
                "rel_offset": rel_offset,
            }
        )
    return entries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--list-only", action="store_true")
    parser.add_argument("--seqs", nargs="*", help="Sequence names to download (e.g., kope67-00-00025200)")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw_modd2"))
    args = parser.parse_args()

    entries = read_central_directory(ZIP_URL)
    seq_stats = defaultdict(lambda: {"count": 0, "bytes": 0, "sample": ""})
    for e in entries:
        if e["name"].endswith("/"):
            continue
        parts = e["name"].split("/")
        seq = parts[1] if len(parts) > 2 else parts[0]
        seq_stats[seq]["count"] += 1
        seq_stats[seq]["bytes"] += e["comp_size"]
        if not seq_stats[seq]["sample"]:
            seq_stats[seq]["sample"] = e["name"]

    print(f"Found {len(seq_stats)} top-level groups:")
    for seq in sorted(seq_stats):
        st = seq_stats[seq]
        print(f"  {seq}: {st['count']} files, {st['bytes']/(1024**2):.1f} MB | e.g. {st['sample']}")


if __name__ == "__main__":
    main()
