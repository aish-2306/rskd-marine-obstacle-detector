# Failure Analysis — Split B Test Set (`kope81` unseen boat outing, ONNX model)

Color legend in every image: **Green = Ground Truth (`GT`)**, **Red = Model Prediction (`Pred`, conf ≥ 0.25)**.

---

## 1. `failure_1_false_positive_negative_frame.png`
- **Source frame:** `kope81-00-00000560-00001080_00000564L` (GT=0, TP=0, FP=1, FN=0)
- **What went wrong:** False positive (`Pred 0.32`) directly on the **mast/spreader hardware high in the sky** of a moored sailboat on the left side of the marina.
- **Visual cause:** Training outings (`kope67`, `kope71`, `kope82`) contained mostly open water with overcast haze rather than dense marina rigging against bright blue sky. Because Split B stopped at epoch 1 before learning strong spatial context, it fired on a high-contrast dark cross-bar silhouette against bright clouds — well above the waterline.
- **What to change:** Apply a **sea-edge / horizon mask** (MODD2 provides `sea_edge` polygons per frame) so detections strictly in the sky are suppressed, add hard-negative marina/rigging frames, and stabilize training with lower learning rate + stronger color/lighting augmentation.

## 2. `failure_2_false_negative_small_object.png`
- **Source frame:** `kope81-00-00000560-00001080_00000812L` (GT=1, TP=0, FP=0, FN=1)
- **What went wrong:** Complete miss of a **tiny floating obstacle (~5×4 px)** clipped on the **extreme left frame border** right where the dark hillside meets bright backlit water.
- **Visual cause:** Downsampling native `1278×958` frames to `640×480` reduces a distant buoy to roughly **half a stride-8 P3 feature-map cell**, and border truncation strips away the surrounding water contrast cues. Note that **73.0%** of all boxes in our prepared dataset are `< 16×16 px` at `640×480`.
- **What to change:** Switch to **higher-resolution or horizon-band tiled inference** (e.g., `1280` or two overlapping tiles across the horizon — analyzed in Scaling Q2), or add a **stride-4 P2 detection head** to preserve tiny-object features.

## 3. `failure_3_bad_localization_low_iou.png`
- **Source frame:** `kope81-00-00021520-00022080_00021752L` (GT=3, TP=0, FP=1, FN=3, max bad IoU=0.492)
- **What went wrong:** Three stacked failures in one frame:
  1. **Near-miss localization on distant buoy (right):** Predicted box reached **IoU 0.492**, missing the AP@0.5 cutoff by `0.008` because on an ~8×8 px target a **1-pixel shift** flips a TP into an FP+FN.
  2. **Missed massive cruise ship (*MSC Sinfonia*):** Completely invisible to the detector.
  3. **Missed foreground buoy in front of the ship's hull:** Blends directly into the white superstructure behind it.
- **Visual cause:** Severe **domain & scale shift** — the sky is blown out to pure white glare (`RGB ≈ 255,255,255`), and no giant white passenger ship appeared in the three training outings.
- **What to change:** Include large-vessel imagery (ferries, ships, barges) and synthetic glare/overexposure augmentation (`hsv_v`, local highlight clipping). For small buoys, report a center-distance or IoU@0.25 safety metric alongside mAP50.

## 4. `failure_4_false_negative_crowded_or_large.png`
- **Source frame:** `kope81-00-00021520-00022080_00022068L` (GT=4 with nested/split boxes, TP=0, FP=0, FN=4)
- **What went wrong:** Total miss of both the **large close-up green solar navigation buoy** dead-center in the frame and the **entire cruise ship behind it**.
- **Visual cause:** **Extreme foreground scale shift + heavy occlusion + nested GT boxes.** Because **73.0%** of training boxes are `< 16×16 px`, the detector has rarely seen a close-range obstacle occupying ~25% of frame height. The buoy also splits the cruise ship hull and produces overlapping/nested ground-truth boxes.
- **What to change:** Balance training object scales (multi-scale training, close-range copy-paste augmentation) and clean/document nested overlapping annotations before training.

## 5. `failure_5_extra_error_diverse.png`
- **Source frame:** `kope81-00-00021520-00022080_00021656L` (GT=3, TP=0, FP=3, FN=3, max bad IoU=0.369)
- **What went wrong:** Two false positives on the dark **portholes/deck openings** on the left side of the white cruise ship (`Pred 0.27`, `Pred 0.25`), one **partial box** covering only the top frame of the central buoy (`Pred 0.55`, IoU `0.369`), and complete misses on the cruise ship and far-right distant buoy.
- **Visual cause:** After only 1 epoch of cross-outing generalization, the detector behaves like a crude **"small dark blob on bright flat background"** finder — mistaking dark hull windows on the bright white ship for floating buoys on bright hazy water.
- **What to change:** Add large vessels with repeating hull windows as negative-context examples, apply stronger regularization/color jitter so training generalizes past epoch 1, and fuse a lightweight **water/sea-edge segmentation mask** so hull-above-waterline windows are filtered out.
