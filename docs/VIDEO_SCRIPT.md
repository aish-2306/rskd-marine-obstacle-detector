# Walkthrough Video Script — 5 to 8 Minutes (Target: ~6:30)

> **Recording checklist before you hit Record:**
> - Voice clearly audible (no face required).
> - Terminal font large and legible (14–16 pt).
> - Screen resolution 1080p.
> - **Fresh clone ready** in a separate temp folder (`docker compose up --build` tested once beforehand on a Docker host or GitHub Codespaces so image layers are cached or run fast on camera — note clearly if you skip slow pull wait).
> - Open browser tabs: `http://localhost:8080`, `README.md`, `artifacts/eda/eda_20_random_frames.png`, and `artifacts/failures/`.
> - Upload final video as **Unlisted YouTube** (no login/access prompt!).

---

## Segment 1 — Start It From a Fresh Clone `[0:00 – 1:15]`

**On screen:** Terminal in an empty folder. Run:
```bash
git clone https://github.com/aish-2306/<repo-name>.git rskd_demo
cd rskd_demo
ls -la
docker compose up
```
Once containers report healthy, run in a second terminal tab:
```bash
curl -s http://localhost:8080/health
```

**Say:**
> "Hi, I'm Vaishnavi Somarouthu, and this is my submission for RSKD Labs CV-1 — a CPU-only marine obstacle detector served as a complete product.
> I'm starting from a completely fresh clone right here. Notice there's no dataset committed — only the code, split manifests, training logs, sample inputs, failure images, and our exported 10.2 MB ONNX model.
> Running one command — `docker compose up` — brings up three services: the FastAPI model service running ONNX Runtime on CPU with zero PyTorch inside Docker, the static web UI, and an Nginx gateway exposing everything at a single address: `localhost:8080`.
> Hitting `/health` confirms `modd-yolo11n-split-b` version `1.0.0` is loaded and ready on CPU."

---

## Segment 2 — Use It: Normal Input + Bad Input `[1:15 – 2:30]`

**On screen:** Open `http://localhost:8080`.
1. Click **Sample 2 (Obstacle)** → show boxes + latency + JSON drawer.
2. Drag the **Confidence Slider** from `0.25` down to `0.10` and up to `0.60` so boxes appear/disappear live.
3. Toggle **Show server-annotated PNG** briefly to confirm server rendering.
4. Click **Sample Clip (~6s)** in the Video tab → show playable H.264 annotated video + per-frame JSON.
5. **Bad input demo #1:** Upload a `.txt` file or broken image file in the Image tab → show clear error message (`Unsupported image format '.txt'...` / `Could not decode image...`).
6. **Bad input demo #2 (optional via curl):**
   ```bash
   curl -i -X POST http://localhost:8080/detect -F "file=@README.md"
   curl -i -X POST http://localhost:8080/detect/video -F "file=@<25s-clip.mp4>"
   ```

**Say:**
> "Here's the web page served through Nginx on port 8080. Let's run a normal sample image — we get the bounding boxes, latency in milliseconds, model name, and full JSON output. Dragging the confidence slider filters boxes live, and toggling 'Show server-annotated PNG' shows the exact PNG returned by the backend.
> Next, let's switch to the Video tab and run our 6-second sample clip from the unseen Split B test outing. It decodes on CPU, runs ONNX per frame, transcodes to browser-playable H.264, and returns both the annotated clip and boxes per frame.
> Now let's test what happens on bad inputs: uploading a text file or corrupt image returns HTTP 400 with a clear JSON error message displayed directly in the UI — and uploading a video longer than 20 seconds is also cleanly rejected with HTTP 400 before processing."

---

## Segment 3 — How It Works: Trace One Request Through Code `[2:30 – 3:45]`

**On screen:** Switch to VS Code / editor and walk smoothly through 4 files:
1. `app/web/app.js` — `runDetection()` calling `fetch("/detect", { method: "POST", body: formData })`.
2. `app/nginx/nginx.conf` — `location = /detect { proxy_pass http://api_backend/detect; }`.
3. `app/api/main.py` — `detect_image()` validating extension, size, `conf`, `cv2.imdecode`, then calling `det.predict(...)` and `draw_detections(...)`.
4. `app/api/detector.py` — `MODDONNXDetector` (`letterbox` → BGR→RGB → `/255.0` → `ort.InferenceSession` with `CPUExecutionProvider` and `intra_op_num_threads=8` → pure-NumPy `nms_boxes`).
5. Briefly flash `scripts/eval_models.py` importing `MODDONNXDetector` AND `tests/test_api.py` asserting exact box equality.

**Say:**
> "Let's trace one image request from click to response.
> First, `app.js` sends a multipart `POST /detect` request to the same origin. Nginx routes `/detect`, `/detect/video`, and `/health` to the `api` container on port 8000 while serving static assets from `web`.
> In `app/api/main.py`, `detect_image` validates the extension, size limit, confidence range, and decodes the image bytes with OpenCV — returning 400 or 422 on anything invalid.
> Then it calls `MODDONNXDetector.predict` in `app/api/detector.py`, which performs 640×640 letterboxing, ONNX Runtime CPU inference, and pure-NumPy NMS so we never pull PyTorch into Docker.
> Crucially, our offline evaluation script `scripts/eval_models.py` imports this exact same `MODDONNXDetector` class, and `pytest tests/test_api.py` asserts the API returns identical boxes to offline evaluation."

---

## Segment 4 — What You Did: Decisions, Results, AI Usage & Verification `[3:45 – 5:30]`

**On screen:** Show `artifacts/eda/eda_20_random_frames.png`, then the Results Table in `README.md`, then `artifacts/logs/modd_split_b/results.csv`, then `git log --oneline`.

**Say:**
> "First, on data: the MODD v1.0 host `vision.fe.uni-lj.si` was unreachable during development, so I switched to the official University of Ljubljana ViCoS Lab successor, **MODD2**, on `box.vicos.si` — and documented that transparently. Using HTTP range requests on the remote ZIP64 directory, I pulled only the **left-camera** frames from 12 sequences across 5 distinct boat outings — avoiding both a 5.65 GB download and stereo-pair leakage.
> Inspecting 20 random frames before training revealed four big things: boxes in MODD2 are `[x, y, w, h]` at `1278×958`, **73%** of boxes shrink below `16×16` pixels at `640×480` (71 dropped under 2 px), some GT boxes are nested inside larger vessels, and lighting shifts drastically across outings — greenish haze in `kope67`, cool fog in `kope82`, bright blue glare in `kope81`.
>
> For honest testing, I built **two splits** with the exact same frame counts (`1,149` train / `270` val / `272` test) and trained `YOLO11n` identically on both.
> Here's the honest result — **Split B first**:
> - Our ONNX model on unseen outing `kope81` scores **`0.0594` mAP50** (`0.0609` PyTorch).
> - Zero-shot COCO `boat` scores **`0.1246` mAP50** — missing buoys/debris (`319` FN) and firing on unannotated moored boats (`284` FP), yet still beating our 1-epoch Split B checkpoint.
> - **Split A (random frames)** looks amazing at **`0.7965` mAP50** — a massive **0.74** gap — purely because adjacent frames 4 frames apart leaked between train and test.
>
> Looking at `results.csv` explains why: in Split B, `val/cls_loss` shot up from `2.99` to `5.17` while `train/cls_loss` dropped to `0.72` — the model overfit to `kope67`'s green haze after epoch 1.
> On export and speed: on my i5-12500H CPU, PyTorch took `175.45 ms/frame`. Default ONNX Runtime took `160.20 ms` because it oversubscribed all 16 hybrid P/E threads — **pinning `intra_op_num_threads=8` cut latency 3.3× to `52.55 ms/frame`** (`48.8 ms` median). Raw tensor parity on identical `640×640` input is `4.2e-5` mean error.
>
> On AI usage: I used an AI assistant to scaffold scripts, FastAPI/Nginx/Docker configs, UI code, and draft documentation. I verified everything directly — inspecting the `.mat` format, the 20 EDA frames, all 5 failure images, `git log` history, the thread-scaling sweep, raw ONNX parity, and `8/8` passing pytest checks."

---

## Segment 5 — What Still Fails & What I'd Do Next `[5:30 – 6:30]`

**On screen:** Flip through the 5 images in `artifacts/failures/`.

**Say:**
> "Finally, here are five real failure cases from Split B test (`kope81`):
> 1. **Sky/rigging false positive:** Fires on a sailboat mast spreader high in the sky — fixable with MODD2's `sea_edge` horizon mask.
> 2. **Tiny border buoy miss:** A ~5×4 pixel buoy clipped on the left frame edge shrinks below one stride-8 cell.
> 3. **Glare & IoU brittleness:** A distant buoy reached IoU `0.492` (just below 0.50), while a huge white cruise ship went undetected under blown-out sky.
> 4. **Close-range occlusion & scale shift:** A massive foreground buoy in front of the cruise ship; 73% of training boxes were `<16×16` pixels.
> 5. **Hull window false positives:** Dark portholes on the bright cruise ship look like dark buoys on bright hazy water.
>
> If I had another week, I'd: (1) include more outings and large-vessel imagery with synthetic glare/color augmentation so training generalizes past epoch 1, (2) add a horizon-band **tiled inference** path or stride-4 P2 head for tiny buoys, (3) filter detections using a lightweight water-segmentation mask (`sea_edge`), and (4) measure recall with an IoU-tolerant safety metric alongside mAP50.
> Thanks for watching!"
