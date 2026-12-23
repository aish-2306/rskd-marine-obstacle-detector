# Scaling Questions — RSKD Labs CV-1

Each answer uses actual measured CPU numbers from our `12th Gen Intel(R) Core(TM) i5-12500H` (ONNX Runtime CPU, `modd_split_b.onnx`, `640×480` frames resized into `640×640` letterbox):
- Single-thread (`intra_op_threads=1`): **`286.3 ms/frame`** (`3.49 FPS/thread`)
- Tuned 8-thread worker (`intra_op_threads=8`): **`52.55 ms/frame` mean** (`48.77 ms` median, `73.30 ms` p95 → **`19.03 FPS/worker`**)
- Note: 8-thread scaling efficiency is `19.03 / (8 × 3.49) ≈ 68%`.

---

## 1. Twenty cameras (185 words)

Workload: `20 boats × 10 FPS = 200 FPS` total.

Using my measured **single-thread** speed (`286.3 ms/frame` = `3.49 FPS/core`), you need `200 / 3.49 = 57.3 → 58` vCPUs raw. With 70% target utilization headroom (for H.264 decode, NMS, HTTP I/O, and burst safety), plan for `58 / 0.70 = 83` vCPUs. Alternatively, running **8-thread** workers (`52.55 ms/frame` = `19.03 FPS/worker`) requires `ceil(200 / 19.03) = 11` workers × `8` threads = `88` vCPUs raw (`~126` vCPUs at 70% load), because parallelizing one small frame suffers ~68% scaling efficiency. So running **one 1-thread worker per stream/core** beats wide intra-op threading for aggregate throughput.

Two changes to cut cores:
1. **INT8 quantization (~1.8–2.5× speedup):** Cuts raw demand from `58` to `~25–32` cores (`~36–46` with headroom). **Cost:** Small quantization error blurs low-contrast distant buoys (73% of MODD2 boxes are `<16×16 px`), raising missed-buoy false negatives.
2. **Adaptive frame rate (10 FPS → 3 FPS in open water, 10 FPS near shore/detections):** Drops average load ~60% to `~23` cores raw. **Cost:** Up to `333 ms` blind delay before spotting a fast crossing craft or sudden floating debris.

---

## 2. Sharper cameras: 640×480 → 1920×1080 (179 words)

Because **73.0%** of our `640×480` boxes are already `<16×16 px` (and 71 sub-2px boxes vanished on downsampling), **shrinking 1080p to 640×640 throws away the upgrade.**

- **Shrink to 640×640:** Still **`52.55 ms/frame`** (plus ~3 ms resize ≈ `56 ms`), but distant 1080p buoys (~12 px) collapse back to ~4 px and remain invisible.
- **Retrain at 1280×1280 or 1920×1088:** Compute scales roughly linearly with input pixels. Relative to `640×640` (`409,600` px):
  - `1280×1280` (`4×` pixels) ≈ `4 × 52.55 ≈ 210 ms/frame` (`~4.8 FPS`).
  - `1920×1088` (`5.1×` pixels) ≈ `5.1 × 52.55 ≈ 268 ms/frame` (`~3.7 FPS`).
- **Horizon-band tiling (my choice):** Only the middle/lower horizon strip holds water obstacles; sky occupies ~40% of pixels. Cropping a `1920×512` horizon band into **3 overlapping `640×640` tiles** preserves native 1:1 buoy pixels with **no retraining needed first**. Compute: `3 × 52.55 ms + ~6 ms crop/stitch/NMS ≈ 164 ms/frame` (`~6.1 FPS`), assuming fixed camera pitch (add IMU roll stabilization or 2 vertical rows if waves pitch heavily). Once data exists, fine-tune at `640×640` tiled crops so the model sees native-scale buoys.

---

## 3. New waters: picking 1,000 of 100,000 frames (183 words)

First, **deduplicate temporally** (e.g., keep 1 frame per second or discard pairs with high perceptual-hash/embedding similarity) so the 1,000 labels don't collapse onto a handful of boring harbour stills.

Then allocate the **1,000-frame budget** across three buckets:
1. **500 uncertainty + disagreement frames:** Images where detections hover near the threshold (`0.15–0.45`), flicker on/off across adjacent frames (temporal inconsistency), or disagree between our Split B ONNX model and the zero-shot COCO `boat` baseline (catches large ships our model missed in `failure_3` and `failure_4`).
2. **300 visual-diversity frames:** Cluster image embeddings (e.g., k-means over lightweight CNN/MobileNet features) stratified by brightness, colour cast, and glare so overcast, backlit, night, and marina scenes are all covered.
3. **200 random control frames:** Unbiased sample from the new harbour to estimate true deployment precision/recall later.

**Preventing regression on old waters:** Maintain a **frozen Split B regression test set** (plus 100 hard negatives and small-buoy cases from `kope67/71/75/81/82`). Promote the retrained model only if: (a) new-harbour val mAP50 improves significantly, **and** (b) old-water mAP50 and small-buoy recall drop by `<1%` with zero spike in false positives on negative open-water frames.

---

## 4. Failing quietly: salt buildup drift monitoring (173 words)

Without live labels, I would track **image-health metrics** and **prediction-distribution metrics** per boat, aggregated hourly and compared against each vessel's clean-lens rolling baseline:

**What to record:**
- **Image quality:** Laplacian variance (sharpness/blur) across the horizon band, RMS contrast, saturation histogram / clipped white-pixel fraction, and mean RGB channel drift (salt film causes milky low-contrast veil).
- **Detection behaviour:** Detections per frame, median confidence score, fraction of low-confidence (`0.15–0.30`) borderline boxes, frame-to-frame track persistence (short-lived flickers), and mean box area.
- **Environmental context:** Timestamp, solar elevation, GPS speed, and sea-state/IMU pitch variance (to separate fog/night/rain from lens salt).

**Alarm triggers (sustained, not single-frame spikes):**
- **Warning (log + suggest lens wipe):** Horizon-band Laplacian variance drops `>30%` **and** RMS contrast drops `>20%` during clear daytime conditions (`sun >15°`) over **3 consecutive hours**, or 7-day rolling detection rate falls `>25%` vs matched lighting/location baseline.
- **Critical (operator alert / degrade autonomy):** Image sharpness drops `>50%` **or** median detection confidence drops `>0.15` for **24 hours**, especially if paired with near-zero detections near charted harbours/buoys (known positive zones).

---

## 5. Air-gapped site: initial install & 3-month update (179 words)

**First install (zero internet on site):**
1. On an internet-connected build host, pin exact versions and export:
   - Docker image tarballs (`docker save api web nginx:1.27-alpine -o rskd_images_v1.0.tar`), ensuring the slim API image contains only `onnxruntime`, `opencv-python-headless`, `numpy`, and `fastapi` (no PyTorch).
   - Offline Python wheelhouse (`pip download -r requirements.txt -d wheelhouse/`) for rebuilds/audits.
   - `docker-compose.yml`, Nginx config, `modd_split_b_v1.0.onnx`, and `samples/`.
2. Generate `SHA256SUMS` over every artifact and sign the manifest with an offline GPG/Ed25519 key (public key pre-installed at the site).
3. Transfer via encrypted, write-protected/scanned USB drive; verify `sha256sum -c` and signature before running `docker load -i ... && docker compose up -d`.

**Three-month model update & rollback:**
- Ship only the versioned ONNX file (`modd_split_b_v1.1.onnx`), `metadata.json`, updated `SHA256SUMS`, and signature—no container rebuild needed unless code changed.
- Verify signature/checksum, load alongside `v1.0` (never overwrite), and smoke-test via `/health` and golden test images/expected boxes.
- Switch via atomic symlink/env update (`MODEL_PATH`) and keep `v1.0` pinned for 30 days.
- **Rollback:** Point `MODEL_PATH` back to `v1.0`, restart API (`<10 s` downtime), and log the incident for offline triage.
