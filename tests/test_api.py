"""API and parity test suite for the RSKD Marine Obstacle Detector."""

from __future__ import annotations

import io
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "artifacts" / "models" / "modd_split_b.onnx"
os.environ["MODEL_PATH"] = str(MODEL_PATH)

from app.api.detector import MODDONNXDetector  # noqa: E402
from app.api.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    if not MODEL_PATH.exists():
        pytest.skip("ONNX model not yet exported.")
    with TestClient(app) as c:
        yield c


def _make_png_bytes(w: int = 640, h: int = 480) -> bytes:
    img = np.full((h, w, 3), (180, 120, 40), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _make_mp4_bytes(path: Path, seconds: float = 2.0, fps: int = 10, w: int = 320, h: int = 240) -> bytes:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    for i in range(int(seconds * fps)):
        frame = np.full((h, w, 3), (120, (i * 7) % 255, 60), dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path.read_bytes()


def test_health(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["ready"] is True
    assert "model" in body and body["model"]
    assert "version" in body and body["version"]


def test_detect_valid_image_and_parity(client: TestClient) -> None:
    sample = ROOT / "samples" / "sample_2.jpg"
    if sample.exists():
        img_bytes = sample.read_bytes()
        img_name = "sample_2.jpg"
        img_bgr = cv2.imread(str(sample))
    else:
        img_bytes = _make_png_bytes()
        img_name = "synthetic.png"
        img_bgr = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)

    resp = client.post(
        "/detect",
        files={"file": (img_name, img_bytes, "image/jpeg")},
        data={"conf": "0.25"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "boxes" in body and isinstance(body["boxes"], list)
    assert body["annotated_image_base64"]

    # Direct parity check: API boxes MUST equal MODDONNXDetector boxes exactly
    det = MODDONNXDetector(str(MODEL_PATH), default_conf=0.25)
    direct_boxes = [d.to_dict() for d in det.predict(img_bgr, conf_threshold=0.25)]
    assert body["boxes"] == direct_boxes


def test_detect_rejects_corrupt_image(client: TestClient) -> None:
    resp = client.post("/detect", files={"file": ("broken.png", b"not-a-real-image", "image/png")})
    assert resp.status_code == 400
    assert "detail" in resp.json()


def test_detect_rejects_unsupported_extension(client: TestClient) -> None:
    resp = client.post("/detect", files={"file": ("notes.txt", b"hello world", "text/plain")})
    assert resp.status_code == 400
    assert "Unsupported" in resp.json()["detail"]


def test_detect_rejects_bad_confidence(client: TestClient) -> None:
    resp = client.post(
        "/detect",
        files={"file": ("ok.png", _make_png_bytes(), "image/png")},
        data={"conf": "1.5"},
    )
    assert resp.status_code == 422


def test_detect_video_valid(client: TestClient, tmp_path: Path) -> None:
    vid_bytes = _make_mp4_bytes(tmp_path / "short.mp4", seconds=1.5, fps=10)
    resp = client.post(
        "/detect/video",
        files={"file": ("short.mp4", vid_bytes, "video/mp4")},
        data={"conf": "0.25", "frame_stride": "2"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["frames_processed"] > 0
    assert body["annotated_video_base64"]
    assert len(body["frames"]) == body["frames_processed"]


def test_detect_video_rejects_over_20_seconds(client: TestClient, tmp_path: Path) -> None:
    vid_bytes = _make_mp4_bytes(tmp_path / "too_long.mp4", seconds=22.0, fps=5, w=160, h=120)
    resp = client.post(
        "/detect/video",
        files={"file": ("too_long.mp4", vid_bytes, "video/mp4")},
    )
    assert resp.status_code == 400
    assert "20" in resp.json()["detail"]


def test_detect_video_rejects_corrupt(client: TestClient) -> None:
    resp = client.post(
        "/detect/video",
        files={"file": ("bad.mp4", b"corrupted video bytes", "video/mp4")},
    )
    assert resp.status_code == 400
