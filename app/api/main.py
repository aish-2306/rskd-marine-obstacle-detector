"""FastAPI service for marine obstacle detection using ONNX Runtime on CPU.

Required endpoints (exact paths):
  - GET  /health        -> model name, version, and readiness status
  - POST /detect        -> accepts an image, returns boxes + annotated PNG (base64)
  - POST /detect/video  -> accepts a clip <= 20s, returns annotated clip (base64) + boxes per frame
"""

from __future__ import annotations

import base64
import os
import shutil
import subprocess
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .detector import MODDONNXDetector, draw_detections

MODEL_PATH = os.getenv("MODEL_PATH", "/models/modd_split_b.onnx")
MODEL_NAME = os.getenv("MODEL_NAME", "modd-yolo11n-split-b")
MODEL_VERSION = os.getenv("MODEL_VERSION", "1.0.0")
DEFAULT_CONF = float(os.getenv("DEFAULT_CONF", "0.25"))
IOU_THRESHOLD = float(os.getenv("IOU_THRESHOLD", "0.45"))
ORT_INTRA_OP_THREADS = int(os.getenv("ORT_INTRA_OP_THREADS", str(min(8, os.cpu_count() or 1))))
MAX_VIDEO_SECONDS = 20.0
MAX_IMAGE_BYTES = 20 * 1024 * 1024   # 20 MB
MAX_VIDEO_BYTES = 100 * 1024 * 1024  # 100 MB

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

detector_holder: dict[str, MODDONNXDetector | None] = {"detector": None}


def get_detector() -> MODDONNXDetector:
    det = detector_holder.get("detector")
    if det is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded yet. Verify MODEL_PATH points to a valid ONNX file.",
        )
    return det


@asynccontextmanager
async def lifespan(_: FastAPI):
    if os.path.isfile(MODEL_PATH):
        detector_holder["detector"] = MODDONNXDetector(
            model_path=MODEL_PATH,
            iou_threshold=IOU_THRESHOLD,
            default_conf=DEFAULT_CONF,
            intra_op_threads=ORT_INTRA_OP_THREADS,
            model_name=MODEL_NAME,
            model_version=MODEL_VERSION,
        )
    yield
    detector_holder["detector"] = None


app = FastAPI(
    title="RSKD Marine Obstacle Detector API",
    version=MODEL_VERSION,
    description="CPU-only ONNX Runtime obstacle detection service trained on MODD v1.0.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _validate_conf(conf: float | None) -> float:
    if conf is None:
        return DEFAULT_CONF
    if not (0.01 <= conf <= 0.99):
        raise HTTPException(
            status_code=422,
            detail=f"Confidence threshold must be between 0.01 and 0.99, got {conf}.",
        )
    return float(conf)


def _encode_png_b64(image_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", image_bgr)
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode annotated image as PNG.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _transcode_to_h264_mp4(src_path: Path, dst_path: Path) -> bool:
    """Transcode OpenCV output to browser-playable H.264 MP4 if ffmpeg is available."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    try:
        proc = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(src_path),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "26",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-an",
                str(dst_path),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=120,
            check=False,
        )
        return proc.returncode == 0 and dst_path.exists() and dst_path.stat().st_size > 0
    except Exception:
        return False


@app.get("/health")
def health() -> dict[str, Any]:
    det = detector_holder.get("detector")
    ready = det is not None
    return {
        "status": "ready" if ready else "not_ready",
        "ready": ready,
        "model": det.model_name if det else MODEL_NAME,
        "version": det.model_version if det else MODEL_VERSION,
        "runtime": "onnxruntime-cpu",
        "model_path": MODEL_PATH,
    }


@app.post("/detect")
async def detect_image(
    file: UploadFile = File(...),
    conf: float | None = Form(default=None),
    conf_query: float | None = Query(default=None, alias="conf"),
) -> dict[str, Any]:
    """Detect marine obstacles in a single uploaded image."""
    det = get_detector()
    threshold = _validate_conf(conf if conf is not None else conf_query)

    filename = file.filename or "upload"
    ext = Path(filename).suffix.lower()
    content_type = (file.content_type or "").lower()
    if ext and ext not in ALLOWED_IMAGE_EXTS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported image format '{ext}'. "
                f"Allowed formats: {', '.join(sorted(ALLOWED_IMAGE_EXTS))}."
            ),
        )
    if content_type and not content_type.startswith("image/") and content_type != "application/octet-stream":
        raise HTTPException(
            status_code=400,
            detail=f"Expected an image upload, but received content type '{content_type}'.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"Image file is too large ({len(raw_bytes)/(1024*1024):.1f} MB). Max is 20 MB.",
        )

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image_bgr is None or image_bgr.size == 0:
        raise HTTPException(
            status_code=400,
            detail="Could not decode image. The file may be corrupted or not a valid image.",
        )

    detections, inference_ms = det.predict(image_bgr, conf_threshold=threshold, return_timing=True)
    annotated = draw_detections(image_bgr, detections)
    annotated_b64 = _encode_png_b64(annotated)
    h, w = image_bgr.shape[:2]

    return {
        "model": det.model_name,
        "version": det.model_version,
        "filename": filename,
        "image_width": w,
        "image_height": h,
        "conf_threshold": threshold,
        "inference_ms": round(inference_ms, 2),
        "num_detections": len(detections),
        "boxes": [d.to_dict() for d in detections],
        "annotated_image_base64": annotated_b64,
        "annotated_image_mime": "image/png",
    }


@app.post("/detect/video")
async def detect_video(
    file: UploadFile = File(...),
    conf: float | None = Form(default=None),
    conf_query: float | None = Query(default=None, alias="conf"),
    frame_stride: int = Form(default=1),
) -> dict[str, Any]:
    """Detect marine obstacles in an uploaded video clip (maximum 20 seconds)."""
    det = get_detector()
    threshold = _validate_conf(conf if conf is not None else conf_query)
    if frame_stride < 1 or frame_stride > 10:
        raise HTTPException(
            status_code=422,
            detail=f"frame_stride must be between 1 and 10, got {frame_stride}.",
        )

    filename = file.filename or "upload.mp4"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported video format '{ext or 'unknown'}'. "
                f"Allowed formats: {', '.join(sorted(ALLOWED_VIDEO_EXTS))}."
            ),
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")
    if len(raw_bytes) > MAX_VIDEO_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"Video file is too large ({len(raw_bytes)/(1024*1024):.1f} MB). Max is 100 MB.",
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        in_path = tmp / f"input{ext}"
        raw_out_path = tmp / "annotated_raw.mp4"
        h264_out_path = tmp / "annotated_h264.mp4"
        in_path.write_bytes(raw_bytes)

        cap = cv2.VideoCapture(str(in_path))
        if not cap.isOpened():
            raise HTTPException(
                status_code=400,
                detail="Could not open video file. It may be corrupted or use an unsupported codec.",
            )

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0 or not np.isfinite(fps):
            fps = 25.0
        reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        if width <= 0 or height <= 0:
            cap.release()
            raise HTTPException(
                status_code=400,
                detail="Invalid video dimensions. The file appears corrupted.",
            )

        if reported_frames > 0 and (reported_frames / fps) > MAX_VIDEO_SECONDS + 0.25:
            est_sec = reported_frames / fps
            cap.release()
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Video clip is {est_sec:.1f}s long, exceeding the "
                    f"{MAX_VIDEO_SECONDS:.0f}-second limit. Please upload a shorter clip."
                ),
            )

        out_fps = max(1.0, fps / frame_stride)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(raw_out_path), fourcc, out_fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise HTTPException(status_code=500, detail="Failed to initialize output video writer.")

        max_allowed_frames = int(np.ceil((MAX_VIDEO_SECONDS + 0.25) * fps))
        frame_idx = 0
        processed = 0
        total_infer_ms = 0.0
        per_frame_results: list[dict[str, Any]] = []
        t_wall_start = time.perf_counter()

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx >= max_allowed_frames:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"Video clip exceeds the {MAX_VIDEO_SECONDS:.0f}-second limit "
                            f"(stopped at frame {frame_idx} / {frame_idx / fps:.1f}s)."
                        ),
                    )
                if frame_idx % frame_stride == 0:
                    dets, infer_ms = det.predict(frame, conf_threshold=threshold, return_timing=True)
                    total_infer_ms += infer_ms
                    annotated = draw_detections(frame, dets)
                    writer.write(annotated)
                    per_frame_results.append(
                        {
                            "frame_index": frame_idx,
                            "timestamp_sec": round(frame_idx / fps, 3),
                            "num_detections": len(dets),
                            "boxes": [d.to_dict() for d in dets],
                        }
                    )
                    processed += 1
                frame_idx += 1
        finally:
            cap.release()
            writer.release()

        if frame_idx == 0 or processed == 0:
            raise HTTPException(
                status_code=400,
                detail="No readable video frames found. The file may be corrupted.",
            )

        duration_sec = frame_idx / fps
        if duration_sec > MAX_VIDEO_SECONDS + 0.25:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Video clip is {duration_sec:.1f}s long, exceeding the "
                    f"{MAX_VIDEO_SECONDS:.0f}-second limit."
                ),
            )

        # Prefer browser-playable H.264 MP4 when ffmpeg is available
        if _transcode_to_h264_mp4(raw_out_path, h264_out_path):
            final_video_bytes = h264_out_path.read_bytes()
            video_codec = "h264"
        else:
            final_video_bytes = raw_out_path.read_bytes()
            video_codec = "mp4v"

        wall_ms = (time.perf_counter() - t_wall_start) * 1000.0
        avg_ms = total_infer_ms / processed

        return {
            "model": det.model_name,
            "version": det.model_version,
            "filename": filename,
            "width": width,
            "height": height,
            "fps": round(fps, 2),
            "output_fps": round(out_fps, 2),
            "frame_stride": frame_stride,
            "frame_count": frame_idx,
            "frames_processed": processed,
            "duration_sec": round(duration_sec, 2),
            "conf_threshold": threshold,
            "total_inference_ms": round(total_infer_ms, 2),
            "avg_ms_per_frame": round(avg_ms, 2),
            "wall_time_ms": round(wall_ms, 2),
            "video_codec": video_codec,
            "annotated_video_mime": "video/mp4",
            "annotated_video_base64": base64.b64encode(final_video_bytes).decode("ascii"),
            "frames": per_frame_results,
        }
