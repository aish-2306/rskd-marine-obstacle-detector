# Marine Obstacle Detector — RSKD Labs Task CV-1

A CPU-only unmanned boat obstacle detector trained on **MODD2** (12 left-camera sequences, 5 distinct boat outings), exported to **ONNX**, and served behind a single **Nginx gateway** with a **FastAPI** model service and interactive web UI.

> **Dataset availability note:** The official MODD v1.0 host (`vision.fe.uni-lj.si/RESEARCH/modd/modd_dataset1.0.zip`) timed out on HTTP and HTTPS during development. We therefore used the official University of Ljubljana ViCoS Lab successor dataset **MODD2** (`https://box.vicos.si/borja/modd2_dataset/`, same USV camera and `obstacles` + `sea_edge` annotations), taking **12 left-camera sequences** (every 4th frame, resized `1278×958 → 640×480`, 1,691 frames total) with zero stereo-pair leakage. Full datasets are excluded via `.gitignore`.

## Quick Start (One Command)

```bash
git clone https://github.com/aish-2306/rskd-marine-obstacle-detector.git
cd rskd-marine-obstacle-detector
docker compose up --build
```

Open **`http://localhost:8080`** in your browser. Upload an image or video clip (≤ 20 s), adjust the confidence slider, or click the built-in samples (`samples/sample_1.jpg`, `samples/sample_2.jpg`, `samples/sample_clip.mp4`).

### Example API Calls

```bash
# Readiness check
curl -s http://localhost:8080/health

# Image detection (JSON boxes + base64 annotated PNG)
curl -s -X POST http://localhost:8080/detect \
  -F "file=@samples/sample_2.jpg" \
  -F "conf=0.25" | python -m json.tool

# Short video clip (≤ 20 s)
curl -s -X POST http://localhost:8080/detect/video \
  -F "file=@samples/sample_clip.mp4" \
  -F "conf=0.25" -F "frame_stride=2"
```

Bad inputs (corrupt files, unsupported extensions, clips > 20 s, invalid `conf`) return HTTP `400`/`422` with clear `{"detail": "..."}` JSON errors.

## Results Table

**Hardware measured on:** `12th Gen Intel(R) Core(TM) i5-12500H` (12 physical cores / 16 logical threads, Dell G15 laptop, **CPU only**).  
**Test set:** 272 images (`640×480`), `AP@0.5` computed over all predictions (`conf ≥ 0.01`, NMS IoU `0.45`). Timing is mean wall-clock preprocess + forward + postprocess after 5 warmup frames.

| MODEL | SPLIT | MAP50 | MS PER FRAME (CPU) |
|---|---|---|---|
| COCO baseline, no training | B (whole sequences) | **0.1246** | **141.96** |
| Your model (YOLO11n) | A (random frames) | **0.7965** | **162.47** |
| Your model (YOLO11n) | B (whole sequences) | **0.0609** | **175.45** |
| Your model, ONNX (threads=8) | B (whole sequences) | **0.0594** | **52.55** |

### Why Split B Is the Honest Number

To a customer, **we report `0.0594` mAP50 (Split B ONNX)** — **never** `0.7965` (Split A).

- **Split A (`splits/split_a.json`, random frames):** Randomly shuffles sampled frames into train/val/test. Adjacent frames just 4 frames apart from the exact same boat outing appear in both train and test, so the model memorizes the overcast green haze, shoreline, and buoy positions (`val/cls_loss` drops `10.61 → 0.52`, `mAP50 = 0.7965`).
- **Split B (`splits/split_b.json`, held-out outings):** Entire sequences from unseen outings are isolated (`train`: `kope67`, `kope71`, `kope82`; `val`: `kope75`; `test`: `kope81`). Training loss falls `7.02 → 0.72` while `val/cls_loss` climbs `2.99 → 5.17`, peaking at epoch 1 (`0.1438` val mAP50; `0.0609` test mAP50).
- **Baseline comparison:** Zero-shot COCO `boat` (class 8) misses buoys, markers, and small debris (`319/406` FN) and triggers on unannotated moored marina boats (`284` FP), yet still beats our single-epoch Split B checkpoint (`0.1246` vs `0.0609`) on the unseen bright-sky outing `kope81`.
- **ONNX parity & speedup:** With identical `640×640` letterboxed input, raw PyTorch-vs-ONNX output diff is **`4.2e-5` mean (`0.00226` max)**. Test mAP50 matches closely (`0.0609` PyTorch vs `0.0594` ONNX; the `0.0015` gap comes from square `640×640` ONNX vs Ultralytics' default rectangular `480×640` letterbox). `tests/test_api.py` verifies `POST /detect` returns the exact same boxes as the evaluation detector (`app/api/detector.py`).

## Data Sanity Check Findings (`artifacts/eda/eda_20_random_frames.png`)

Inspecting 20 random frames before training revealed four real issues:
1. **Box format mismatch:** MODD2 stores `[x, y, width, height]` in `1278×958` pixels (unlike MODD1's `[x1, y1, x2, y2]`).
2. **Extreme tiny-object skew:** **73.0%** of kept boxes are `< 16×16 px` at `640×480` (**86.8%** `< 32×32 px`); **71** sub-2px boxes vanished on downsampling.
3. **Nested overlapping boxes:** e.g., a small box inside the cruise ship (`kope81-00-00021#00021852L`) and on a skipper's head inside a dinghy (`kope75-00-00013#00013936L`).
4. **Severe lighting/cast shift across outings:** Green overcast haze (`kope67`) vs cool fog (`kope82`) vs bright glare (`kope81`), plus unannotated moored boats/piers outside the `sea_edge` polygon.

## One Design Decision & What It Cost

**Decision:** Export a **fixed-shape `640×640` ONNX model**, drop PyTorch from Docker (`onnxruntime` + `opencv-python-headless` + `numpy`), and pin **`ORT_INTRA_OP_THREADS=8`** (defaulting to `min(8, cpu_count)`).  
**Benefit:** Cut CPU latency **3.34×** vs PyTorch (`175.45 → 52.55 ms/frame`, p95 `352 → 73.3 ms`) and **3.05×** vs untuned ORT (`160.20 → 52.55 ms`, which oversubscribed hybrid P/E cores on the i5-12500H), while shrinking the serving image by several gigabytes.  
**Cost:** Fixed `640×640` padding wastes 25% of input rows on gray letterbox bars compared to native `480×640` (accounting for the slight `0.0015` mAP50 shift), and adds a pure-NumPy NMS implementation to maintain in `app/api/detector.py`.

## What Still Fails (`artifacts/failures/captions.md`)

1. **Sky/rigging false positive** (`failure_1`): Fires on a sailboat mast spreader above the waterline.
2. **Tiny border-clipped buoy miss** (`failure_2`): ~5×4 px buoy falls below 1 feature cell at stride 8.
3. **Glare & IoU sensitivity** (`failure_3`): Distant buoy hits IoU `0.492` (misses 0.50 by `0.008`); cruise ship missed under blown-out white sky.
4. **Close-range occlusion & scale shift** (`failure_4`): Foreground solar buoy occluding cruise ship; training was 73% tiny objects.
5. **Hull window false positives** (`failure_5`): Dark portholes on white ship mistaken for buoys on bright water.

## Repository Layout & Tests

- `app/api/` — Shared `detector.py` (ONNX CPU), `main.py` (FastAPI), slim `Dockerfile` (no PyTorch)
- `app/web/` & `app/nginx/` — Static UI (confidence slider + live overlay) & single-port Nginx gateway
- `splits/` — `split_a.json`, `split_b.json` (exact frame & sequence manifests)
- `artifacts/` — EDA grid/stats, training logs (`results.csv`, `args.yaml`), metrics JSON, 5 failure images + captions, `models/modd_split_b.onnx` (10.2 MB)
- `scripts/` — MODD2 range downloader, prep, train, CPU benchmark, ONNX export/parity, failure analysis
- `docs/` — `SCALING_ANSWERS.md` (5 answers ≤ 200 words), `VIDEO_SCRIPT.md`
- `tests/test_api.py` — Run with `.venv\Scripts\python.exe -m pytest tests/test_api.py -v` (8/8 passed)


*Docker verification:* Verified from a fresh clone using `docker compose up --build` inside GitHub Codespaces (`api`: 348 MB compressed / 1.31 GB unpacked with no PyTorch, `web`: 22.4 MB, `nginx:1.27-alpine`: 21.9 MB). `/health`, `/`, and `/detect` passed through Nginx on port `8080`.

## AI Usage & Credits

An AI coding assistant (Antigravity / Gemini) was used to draft the Python scripts, FastAPI/Nginx/Docker boilerplate, web UI, and documentation, and to execute training/evaluation runs. All box format checks (`[x, y, w, h]`), visual inspections of the 20 EDA frames and 5 failure images, ONNX thread-scaling benchmarks, and split-leakage diagnostics were verified directly from real data and measured outputs. Dataset: **MODD2**, Bovcon et al., ViCoS Lab, University of Ljubljana (`box.vicos.si`). Architecture: **Ultralytics YOLO11n** pretrained on COCO.
