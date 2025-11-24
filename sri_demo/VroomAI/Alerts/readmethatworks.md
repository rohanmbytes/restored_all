# ADASAlerts Node — README (BYTES)

This document explains how the `ADASAlerts` Python node works, how to run it in your eCAL graph, the message formats it expects, the algorithms used for blind-spot and collision alerts, and where to tune/extend it.

---

## 0) TL;DR (Quick Start)

```bash
# 1) Python >=3.8 in a venv is recommended
python -m venv .venv && source .venv/bin/activate

# 2) Install deps (adjust OpenCV flavour as needed)
pip install numpy opencv-python matplotlib
# eCAL Python must be installed separately (system-provided or wheels you built)
# And your project’s proto package must be importable: proto_messages.schemas.proto

# 3) Run the node (from the repo root)
python path/to/adas_alerts.py
```

**Preconditions:**

* eCAL is running; your publishers are sending:

  * Back camera frames on topic **`camera1`** (UYVY, 1080×1920, raw bytes).
  * Front camera frames on topic **`image_front`** (RGB bytes or BGR ndarray).
  * Object detections on topics **`front_object_detection`** and **`back_object_detection`**.
* Proto type: `proto_messages.schemas.proto.data_pb2.Data` where `msg.data` contains **pickled** payloads (see formats below).

**Controls:** Press **Esc** to exit.

---

## 1) What this node does

The node consumes images + detections from front & back cameras and emits **UI windows** showing:

* **Front View** with detection boxes.
* **Back View** with KLT feature points and visual blind-zone boundaries.
* **ADAS Alert** banner that can display one of:

  * `FORWARD COLLISION`
  * `REAR COLLISION`
  * `BLIND SPOT LEFT` / `BLIND SPOT RIGHT` / `BLIND SPOT BOTH`

Internally it implements three checks:

1. **Blind-spot (from the back camera)** using **KLT optical flow** of features sampled in the left/right thirds. If a sufficient proportion of stable feature tracks move **toward/away** the image center (configurable), we raise `blind_left` / `blind_right`.
2. **Forward collision (front camera)** gated by box **x-center in the middle third**, with two triggers:

   * **Height override**: if the bbox covers ≥ `fc_height_frac` of image height.
   * **Area gate** within a **soft center band**: if bbox area ratio ≥ class- or label-specific threshold.
3. **Rear collision (back camera)** similar area test but **only** for boxes whose x-center lies in the **central lane** (outside blind zones), using the same class/label thresholds.

> Note: In this reference implementation, alerts are only **rendered** in a window. Publishing alert messages on eCAL is an easy extension (see §10.2).

---

## 2) Process & Topics

The script attempts to (re-)initialize eCAL defensively and subscribes to:

* **Images**

  * `image_front` → callback `_mk_img_cb('front')`

    * Accepts **BGR ndarray** (H×W×3) **or** raw RGB ndarray; tries RGB→BGR conversion.
  * `camera1` → callback `_mk_img_cb('back')`

    * Accepts **UYVY 1080×1920 raw bytes**. It reshapes to (1080,1920,2) and runs `cv.cvtColor(..., COLOR_YUV2BGR_UYVY)`.

* **Detections**

  * `front_object_detection` → `_mk_det_cb('front')`
  * `back_object_detection`  → `_mk_det_cb('back')`

### 2.1 Detection message **payloads** (pickled into `msg.data`)

Two compatible formats are accepted:

**A. List of dicts** (your segmentation output style):

```python
[
  {
    "xyxy": [x1, y1, x2, y2],   # floats or ints in pixel coords
    "class": 2,                 # optional; numeric class id
    "label": "car",            # optional; string label; if absent, will map from class id
    "confidence": 0.73          # optional; boxes with conf < min_conf are ignored
  },
  ...
]
```

**B. Ultralytics-Result-like objects**:

* Must have `boxes.xyxy`, `boxes.cls` and optional `boxes.conf` tensors/arrays.
* Optional `names` dict maps class id → label.

The node normalizes either format to `{'label', 'box', 'conf', 'cls'}`.

---

## 3) Image handling & sizes

* Inputs are resized to `img_w × img_h` (defaults are `1920//4 × 1080//4 = 480 × 270`).
* KLT processing runs on a **scaled copy** of the back frame controlled by `klt_scale` (e.g., 0.5 → 240×135), to reduce CPU.

**UYVY detail:** For the back camera, the node expects exactly `1080*1920*2` bytes. If mismatched, the frame is dropped with a warning.

---

## 4) Alert logic (algorithms)

### 4.1 Blind-Spot via KLT (back camera)

1. Convert back frame to gray; downscale by `klt_scale`.
2. Periodically (each `redetect_every` frames, or when feature budget is low), detect features with `goodFeaturesToTrack` **only** in left and right thirds (using masks).
3. Track features with `calcOpticalFlowPyrLK` to get motion vectors.
4. Filter vectors shorter than `flow_min_pix * klt_scale`.
5. For each side, compute the proportion whose motion is **toward** the image center (if `motion_mode='away'`, we check `dot(center_vector, motion) < 0`; for `'toward'` use `> 0`).
6. If a side has ≥ `min_pts` features and `(matches / total) ≥ prop_thr`, raise `blind_left` or `blind_right`.

### 4.2 Forward Collision (front camera)

For every detection in the **middle third** of the image (by box center x):

* **Height override:** if `bbox_height / image_height ≥ fc_height_frac` → **immediate alert**.
* **Else** if box center is inside a soft center band (width = `fc_center_frac * image_width`), require `bbox_area / frame_area ≥ need`, where `need` is looked up from:

  1. `ref_size[label]` (if label present)
  2. `ref_size_ids[class_id]` (fallback)
  3. default `0.03`

If any box passes either condition, raise **forward collision**.

### 4.3 Rear Collision (back camera)

Consider only boxes whose **center x** lies in the **central lane**: `(blind_margin, image_width - blind_margin)`. If `bbox_area / frame_area ≥ need` (same lookup), raise **rear collision**.

---

## 5) Parameters & tuning

Constructor signature (selected):

```python
ADASAlerts(
  img_w, img_h,
  ref_size: Dict[str, float],          # label→area ratio thresholds
  ref_size_ids: Optional[Dict[int, float]] = None,
  motion_mode="away",                 # or "toward"; KLT direction test
  min_pts=8,                           # min feature tracks per side
  prop_thr=0.5,                        # required fraction of matching tracks
  redetect_every=15,                   # frames between feature re-dets
  flow_min_pix=6.0,                    # min vector length (pre-scale)
  klt_scale=0.5,                       # downscale factor for KLT
  klt_every=2,                         # skip frames for KLT (budget)
  max_corners_per_side=80,
  fc_height_frac=0.60,                 # height override threshold
  fc_center_frac=1.0/3.0,              # soft center band width
  fc_center_third_only=True,           # strict middle-third gating
  min_conf=0.10,                       # ignore boxes below this
  class_names: Optional[dict] = None,
  debug=True,
  debug_verbose=False
)
```

### 5.1 Suggested starting values (for 480×270)

| Parameter        | Meaning                       | Typical   |
| ---------------- | ----------------------------- | --------- |
| `min_pts`        | Min KLT tracks per side       | 8–20      |
| `prop_thr`       | Fraction of tracks agreeing   | 0.6–0.8   |
| `flow_min_pix`   | Min motion length (pre-scale) | 4–8 px    |
| `klt_scale`      | Back-frame scale for KLT      | 0.5       |
| `klt_every`      | Process KLT every N frames    | 2–3       |
| `fc_height_frac` | Height instant trigger        | 0.55–0.70 |
| `fc_center_frac` | Soft center band width        | 0.33–0.5  |
| `min_conf`       | Detection conf floor          | 0.1–0.3   |

> If you change `img_w/img_h`, the **area ratios** in `ref_size` scale automatically (they’re in frame fraction), but **KLT** thresholds (`flow_min_pix`, `min_pts`) often need retuning.

### 5.2 Class/label thresholds

Defaults are provided for common COCO road users (see `ref_size_by_label` in `__main__`). If your detector uses different labels/ids, ensure `class_names` and `ref_size/ref_size_ids` are aligned.

---

## 6) GUI & Visualization

* Windows: `Front View`, `Back View`, `ADAS Alert`.
* Back view draws green vertical lines at `x = 1/3 W` and `x = 2/3 W` to indicate blind-zone boundaries. Tracked points are drawn as blue dots (scaled back up to full-res coordinates).
* The banner window renders the **current** highest-priority alert text (rear > blind-spot > forward).

> **Known UI typo:** In the provided code, the strings for left/right blind spot in `_draw_and_show` are **swapped**:
>
> ```python
> if 'blind_left' in bs: text = 'BLIND SPOT RIGHT'
> elif 'blind_right' in bs: text = 'BLIND SPOT LEFT'
> ```
>
> Swap these labels to fix the on-screen text.

---

## 7) Message formats in detail

### 7.1 Image payloads (`_data.Data`)

* **Front**: a `numpy.ndarray` (BGR or RGB) pickled into `msg.data` **or** raw bytes that can be interpreted as such. If RGB, the node converts to BGR.
* **Back**: raw bytes of UYVY 1080×1920 (exact size check). Example publisher outline:

```python
# Pseudocode publisher for back camera
from ecal.core.publisher import ProtoPublisher
from proto_messages.schemas.proto import data_pb2 as _data
import cv2 as cv, numpy as np, pickle

pub = ProtoPublisher("camera1", _data.Data)
frame_bgr = ...  # HxWx3 BGR at 1080x1920
uyvy = cv.cvtColor(frame_bgr, cv.COLOR_BGR2YUV_YVYU)  # ensure correct UYVY conversion in your build
msg = _data.Data()
msg.data = pickle.dumps(uyvy.tobytes())
pub.send(msg)
```

Adjust the YUV conversion to match your camera pipeline; the node expects `COLOR_YUV2BGR_UYVY` on receive.

### 7.2 Detection payloads

See §2.1. For testing:

```python
import pickle
sample = [
  {"xyxy": [120,80,220,200], "class": 2, "label": "car", "confidence": 0.9},
]
msg = _data.Data(); msg.data = pickle.dumps(sample)
```

---

## 8) Running & integration notes

* Ensure **eCAL clock** is sane; callbacks rely on steady frame flow. If you see frequent frame drops, check CPU and serialization costs.
* `ProtoSubscriber` callbacks are established in the constructor; if topic names change, edit the `det_topics`, `front_img_topic`, `back_img_topic` strings.
* The script traps failures to init eCAL twice; this helps when running multiple nodes in one process, but normally you run one node per process.

---

## 9) Performance tips

* Lower `img_w/img_h` and `klt_scale` for weaker CPUs.
* Increase `klt_every` to skip more frames for KLT.
* Cap features with `max_corners_per_side`.
* Filter detections by raising `min_conf`.
* Minimize pickle sizes (e.g., cast coords to `float32`, avoid heavy objects in `msg.data`).

---

## 10) Extending the node

### 10.1 Publish alerts on eCAL

Add a publisher, for example:

```python
self.alert_pub = ProtoPublisher("adas_alert", _data.Data)
```

And in `_draw_and_show` (or after computing `bs, fc, bc`), serialize a small dict:

```python
payload = {"rear": bc, "forward": fc, "blind_left": 'blind_left' in bs, "blind_right": 'blind_right' in bs}
msg = _data.Data(); msg.data = pickle.dumps(payload)
self.alert_pub.send(msg)
```

### 10.2 Integrate homography / lane assist

* **Homography**: Use it to map back-camera boxes into a **vehicle-centric** frame to better define blind zones by angle rather than image thirds.
* **LaneAssit**: Use lane boundaries to adapt center bands for `forward/rear` collision (e.g., only alert for objects in ego-lane).
* **CollisionAlert**: Centralize the policy that merges multiple signals and add **hysteresis** to avoid flicker.

### 10.3 Fuse depth or radar

If depth is available, replace area/height gates with **range-rate** (time-to-collision) and lateral offset, which is more robust than 2D heurisics.

---

## 11) Troubleshooting

| Symptom                             | Likely cause                      | Fix                                                                          |
| ----------------------------------- | --------------------------------- | ---------------------------------------------------------------------------- |
| Back frames dropped (size mismatch) | Not UYVY 1080×1920 or not `bytes` | Ensure exact buffer size `1080*1920*2`; verify YUV packing.                  |
| No KLT points                       | Downscale too small / low texture | Raise `klt_scale`; lower `qualityLevel`; reduce `flow_min_pix`; check masks. |
| Blind-spot always on/off            | `motion_mode` or thresholds off   | Try `motion_mode='toward'`; tune `prop_thr`, `min_pts`, `flow_min_pix`.      |
| Forward collision too chatty        | Area/height gates too loose       | Raise `fc_height_frac` and/or `ref_size[...]`; tighten `fc_center_frac`.     |
| Rear collision never triggers       | Boxes outside central lane        | Verify `blind_margin` = `img_w//3`; confirm detection coords after resize.   |
| Label names wrong                   | Class-name map mismatch           | Pass your detector’s `names` dict into `class_names`.                        |
| GUI doesn’t appear                  | Headless environment              | Run with a display; or replace GUI with publishers/logging.                  |

---

## 12) Code hygiene notes (nice-to-have fixes)

* **Duplicate imports**: Several repeated imports (`time`, `typing`, `blindspot`, `homography`, eCAL core). Clean them up.
* **Unused imports**: `BlindSpotDetection`, `homography`, `CollisionAlert` are currently not used.
* **Bug**: Blind-spot label swap in `_draw_and_show` (see §6).
* **ProtoPublisher `3d_bounding_points`** is created in a different file in your repo; not used here.
* Consider extracting **topic names** and thresholds into a YAML/JSON config.
* Consider replacing `pickle` with a compact schema (e.g., flatbuffers/proto payloads) for lower latency.

---

## 13) Reference defaults (from `__main__`)

```python
ref_size_by_label = {
  'person': 0.025,
  'bicycle': 0.020,
  'car': 0.035,
  'motorcycle': 0.025,
  'bus': 0.050,
  'truck': 0.050,
  'train': 0.050,
  'traffic light': 0.010,
  'stop sign': 0.010,
  'bench': 0.015,
  'dog': 0.015,
  'cat': 0.015,
  'horse': 0.030,
  'sheep': 0.030,
  'cow': 0.030,
  'elephant': 0.060,
  'bear': 0.060,
  'zebra': 0.040,
  'giraffe': 0.060,
}
ref_size_by_id = {cid: ref_size_by_label.get(name, 0.03) for cid, name in COCO_NAMES.items()}
```

---

## 14) Minimal test harnesses

### 14.1 Fake detections publisher

```python
from ecal.core.publisher import ProtoPublisher
from proto_messages.schemas.proto import data_pb2 as _data
import pickle, time

front_pub = ProtoPublisher("front_object_detection", _data.Data)
back_pub  = ProtoPublisher("back_object_detection",  _data.Data)

box = {"xyxy": [150,80,260,220], "class": 2, "label": "car", "confidence": 0.95}
while True:
    msg = _data.Data(); msg.data = pickle.dumps([box])
    front_pub.send(msg); back_pub.send(msg)
    time.sleep(0.05)
```

### 14.2 Back camera dummy image

```python
from ecal.core.publisher import ProtoPublisher
from proto_messages.schemas.proto import data_pb2 as _data
import numpy as np, cv2 as cv, pickle, time

pub = ProtoPublisher("camera1", _data.Data)
H, W = 1080, 1920
while True:
    bgr = np.full((H, W, 3), 32, np.uint8)
    cv.putText(bgr, "BACK", (W//2-120, H//2), cv.FONT_HERSHEY_SIMPLEX, 2, (255,255,255), 3)
    uyvy = cv.cvtColor(bgr, cv.COLOR_BGR2YUV_YVYU)  # verify matching UYVY format
    msg = _data.Data(); msg.data = pickle.dumps(uyvy.tobytes())
    pub.send(msg)
    time.sleep(0.05)
```

> Adjust the YUV conversion constant to match your capture path so the receiver’s `COLOR_YUV2BGR_UYVY` reverses it correctly.

---

## 15) Roadmap ideas

* Alert **hysteresis** and debounce windows to avoid flicker.
* **Lane-aware** collision gating (integrate `LaneAssit`).
* **Time-to-collision** estimation using depth or scale-change over time.
* **CAN/eCAL** alert outputs for LEDs, haptics, or audio beeps.
* Prometheus-style **metrics** (alert rate, KLT health, dropped frames) for field telemetry.

