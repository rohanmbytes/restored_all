

# What each file does (at a glance)

* **`main.py`** — A full ADAS alert node. It subscribes to **front/back camera frames** and **detection streams**, runs **KLT optical flow** on the back view for **blind-spot inference**, gates **forward collision** on the front view via bbox geometry, checks **rear collision**, draws a minimal UI, and loops.&#x20;
* **`main1.py`** — A thinner **AlertsRunner** that subscribes to **homography-projected points**, **lane lines**, and **predicted future boxes**, invokes `BlindSpotDetection`, `CollisionAlert`, and `LaneAssit`, then **publishes a packed alert**. Good for wiring other producers/consumers.&#x20;
* **Helpers used by both**

  * `blindspot.py` — contains `BlindSpotDetection.check_proximity_alert(points)` for left/right/both checks in a local XY plane.&#x20;
  * `collsion_alert.py` — contains **circle-vs-AABB** test (`bbox_intersects_circle`) and simple **range** checks for collision.&#x20;
  * `homography.py` — util to load a 3×3 H from YAML and transform points.&#x20;

---

# Deep dive: `main.py` (ADASAlerts)

### 1) Imports, constants, eCAL wiring

`main.py` defines a class **`ADASAlerts`** with everything self-contained: image subscribers, detection adapters, KLT tracking for blind-spot motion, forward/rear collision gates, and a simple UI. It also maps COCO class ids to names. Key imports: OpenCV (`cv2`), NumPy, eCAL publishers/subscribers, and your `_data` proto schema.&#x20;

```python
from lane_assist import LaneAssit
from ecal.core.subscriber import ProtoSubscriber
import proto_messages.schemas.proto.data_pb2 as _data

# COCO label map (used to turn class ids -> names)
COCO_NAMES = { 0:"person", 1:"bicycle", 2:"car", ... }
```

* The constructor **initializes eCAL** (guarded), sets up **topics**:

  * images: `"image_front"` (RGB/BGR) and `"camera1"` (UYVY back camera),
  * detections: `"front_object_detection"`, `"back_object_detection"`.
  * Each topic gets a **callback** that normalizes payloads to internal structures.&#x20;

### 2) Parsing detections from multiple formats

Detections can arrive either as your **list of dicts** (`{"confidence", "class", "xyxy"}`) or an **Ultralytics** result-like object. The callback **adapts both** to a uniform list: `{'label', 'box', 'conf', 'cls'}`. This is crucial: the downstream logic is **model-agnostic**.&#x20;

```python
def _mk_det_cb(self, cam):
    def cb(_, msg, ts):
        raw = pickle.loads(msg.data)
        items = raw if isinstance(raw, (list, tuple)) else [raw]

        for r in items:
            if isinstance(r, dict) and 'xyxy' in r:
                # Your segmentation_results dict → normalized record
                ...
            else:
                # Ultralytics-like: r.boxes.xyxy / r.boxes.cls / r.boxes.conf
                ...
        self.detections[cam] = dets
    return cb
```

**Why this matters:** you can swap detectors (segmentation, YOLO, trackers) without touching the alert logic.&#x20;

### 3) Image decoding and sizing

The image callback handles:

* Back camera as **UYVY 1080×1920** → **BGR** via `cv.COLOR_YUV2BGR_UYVY`.
* Front camera as **RGB bytes** or **BGR ndarray** → coerced to BGR.
* Everything is **resized** to the working resolution (`img_w×img_h`) for **consistent geometry**.&#x20;

```python
if cam == 'back':
    buf = np.frombuffer(raw, dtype=np.uint8)
    frame = buf.reshape((1080, 1920, 2))
    img = cv.cvtColor(frame, cv.COLOR_YUV2BGR_UYVY)
else:
    # front: try RGB→BGR, else leave as-is
img = cv.resize(img, (self.img_w, self.img_h))
```

### 4) Blind-spot via KLT (Lucas–Kanade optical flow)

The method `_blindspot_sides()` is the **heart** of blind-spot detection:

* It maintains a **downscaled** grayscale back image (`klt_scale`) and a feature set `p0` sampled **only** in left/right thirds.
* Tracks features with **PyrLK**; filters by **motion magnitude** and by **dot-product direction** relative to the image center to infer **approach/away** based on `motion_mode`.
* Requires **enough** points (`min_pts`) and a **proportion** (`prop_thr`) to flag a side. Returns `{'blind_left', 'blind_right'}` as a set.&#x20;

```python
p1, st, err = cv.calcOpticalFlowPyrLK(self.old_gray, gray, self.p0, None, **self.lk_params)
# count “matching” motions on left and right thirds
if left_cnt >= self.min_pts and (left_match/left_cnt) >= self.prop_thr:
    sides.add('blind_left')
...
```

**Tuning knobs:** `klt_scale`, `klt_every`, `flow_min_pix`, `min_pts`, `prop_thr`, `redetect_every`, `max_corners_per_side`. All exposed in the constructor to let you budget CPU and control sensitivity at runtime.&#x20;

### 5) Forward collision (front view)

`_forward_collision_now()` inspects **front detections**:

* Enforces **middle third** gating (optional `fc_center_third_only`) so only lane-center objects count.
* **Immediate trigger** if bbox **height fraction** ≥ `fc_height_frac` (a proxy for closeness).
* Otherwise, inside a **soft center band**, require **bbox area ratio** ≥ class-specific **need** (size heuristics via `ref_size` or `ref_size_ids`).&#x20;

```python
h_ratio = (y2 - y1) / h
if h_ratio >= self.fc_height_frac:
    return True
if cx_min_soft <= cx_box <= cx_max_soft:
    if area_ratio >= self._need_area_ratio(label, cls):
        return True
```

### 6) Rear collision (back view)

`_back_collision_gate()` checks **central lane** only (ignores blind-spot thirds) and applies the **same area-ratio** criterion to decide whether a rear vehicle is **too close**.&#x20;

### 7) Drawing and main loop

There’s a simple **debug UI** with three windows:

* **Front View** with bboxes,
* **Back View** with blind-zone guard rails and KLT points,
* **ADAS Alert** canvas showing a **single big word** (FORWARD/REAR/BLIND SPOT).

The `run()` loop steps: **compute bs/fc/bc → draw → waitKey → sleep**. Clean shutdown closes windows and finalizes eCAL.&#x20;

### 8) Example config (`__main__`)

Defaults are tuned for **480×270** working size and moderate sensitivity. You can adjust **class-wise area thresholds** by label or id. Then instantiate and `run()`.&#x20;

```python
node = ADASAlerts(
    img_w=1920//4, img_h=1080//4,
    ref_size=ref_size_by_label,
    ref_size_ids=ref_size_by_id,
    motion_mode="away",
    min_pts=8, prop_thr=0.80,
    redetect_every=15,
    flow_min_pix=6.0,
    fc_height_frac=0.60,
    fc_center_frac=1.0/3.0,
    fc_center_third_only=True,
    klt_scale=0.5, klt_every=2, max_corners_per_side=80,
    debug=True, debug_verbose=False
)
node.run()
```

---

# Deep dive: `main1.py` (AlertsRunner)

`main1.py` wires **three signal sources** into **three alert subsystems** and re-emits a **single alert payload**:

### 1) Subsystems & topics

* Subsystems: `LaneAssit`, `BlindSpotDetection`, `CollisionAlert`.
* Subscribed topics:

  * `"homo_points"` — projected contact points (already homography-warped).
  * `"lane_points"` — lane polylines.
  * `"prediction"` — **future** (track\_id, cx, cy, w, h) tuples for proactive collision.
* Publishes `"alert"` as a pickled list `[blind_spot_alert, collision_alert]`.&#x20;

```python
self.subscriber = ProtoSubscriber("homo_points", _data.Data)
self.subscriber.set_callback(self.bounding_box_callback)

self.subscriber_lane = ProtoSubscriber("lane_points", _data.Data)
self.subscriber_lane.set_callback(self.lane_callback)

self.subscriber_lane = ProtoSubscriber("prediction", _data.Data)
self.subscriber_lane.set_callback(self.prediction)

self.pub_alert = ProtoPublisher("alert", _data.Data)
```

### 2) Callbacks & data shaping

* **prediction**: unpickles into `self.prediction_data`.&#x20;
* **lane\_callback**: converts nested lane objects to plain lists of points.&#x20;
* **bounding\_box\_callback**: appends **homography-space points** into `self.points` (these are already plane-projected—so they’re ready for proximity checks).&#x20;

```python
def lane_callback(...):
    deserialized = pickle.loads(msg.data)
    nested_lanes = [lane.points.tolist() for lane in deserialized[0]]
    self.lane_points = nested_lanes

def bounding_box_callback(...):
    self.threed_bounding_points = pickle.loads(msg.data)
    for p in self.threed_bounding_points:
        self.points.append(p)
```

### 3) Alert fusion

* If **predictions** are present, we run a **circle-vs-box** intersection test around a **bottom-center** reference to quickly flag imminent collisions (`bbox_intersects_circle`).
* Blind-spot uses **`check_proximity_alert(self.points)`**; Lane uses **`check_lane_alert`** (from your `LaneAssit`).
* The two alert dicts are **pickled** and sent on `"alert"`.&#x20;

```python
if self.prediction_data is not None:
    for preds in self.prediction_data:
        if preds is not None:
            self.collsionalert = self.collsiondetector.bbox_intersects_circle(preds)
            break

blind_spot_alert = self.blindspotdetector.check_proximity_alert(self.points)
collision_alert  = self.laneAssit.check_lane_alert((0,0), self.lane_points)

alert_bytes = pickle.dumps([blind_spot_alert, collision_alert])
self.pub_alert.send(_data.Data(data=alert_bytes))
```

> Note: `CollisionAlert.bbox_intersects_circle` performs a **geometric** test in pixel space; `BlindSpotDetection.check_proximity_alert` expects **planar coordinates** (e.g., meters) with thresholds `x_threshold` and `z_threshold`. Keep your **producers** consistent with what each consumer expects.

---

# Quick notes on the helper modules

* **`blindspot.py`**

  * `x_threshold = 0.2`, `z_threshold = 3`.
  * Scans points `(x, y)` and sets **left/right** flags if within Z and near **X window** around `x_threshold`. Returns one of `{left, right, both}` with an alert string. Tune for your **homography scale**.&#x20;

* **`collsion_alert.py`**

  * `bbox_intersects_circle(pred, cx, cy, w, h, circle_x, circle_y, radius)` → fast **AABB–circle** hit test.
  * `check_collision_alert(points, tresh)` → Euclidean distance threshold; `keep_alert(points)` variant with a `range_threshold_kp`.&#x20;

* **`homography.py`**

  * `load_homography_from_yaml(path)` and `apply_homography_to_point(pt, H)` to move image-space points onto your **ground plane**.&#x20;

---



## 0. Overview

This repo contains two runnable nodes:

* `main.py` — **ADAS Alerts Node** (front/back cameras + detectors → blind-spot, forward collision, rear collision + debug UI).&#x20;
* `main1.py` — **Alerts Runner** (consumes homography points, lane polylines, future bbox predictions → publishes fused alerts).&#x20;

Support modules:

* `blindspot.py` (left/right proximity), `collsion_alert.py` (collision geometry), `homography.py` (H-warp utilities).

### Dataflow (big picture)

```
Cameras & Detectors ──eCAL──► main.py (ADASAlerts)
             │                         ├─ Blind-spot (KLT on back view)
             │                         ├─ Forward/Rear collision (front/back bboxes)
             │                         └─ Debug windows
             └─eCAL──► producers ──► main1.py (AlertsRunner)
                                    ├─ BlindSpotDetection(check_proximity_alert)
                                    ├─ CollisionAlert(bbox_intersects_circle / range)
                                    └─ LaneAssit(check_lane_alert) → publishes "alert"
```

## 1. Environment

* Python 3.8+
* `opencv-python` (or `opencv-contrib-python`), `numpy`, `matplotlib`, `ecal5` (Python bindings), and your `_data` protobuf schema installed/importable.
* If you need **ArUco** or extra features, use `opencv-contrib-python`.

## 2. Topics & payloads

* **Images**

  * `image_front` → front image as `np.ndarray` RGB or BGR. (ADASAlerts normalizes.)
  * `camera1` → back image UYVY 1080×1920 bytes. (ADASAlerts converts to BGR.)&#x20;
* **Detections**

  * `front_object_detection`, `back_object_detection`

    * Either **list of dicts** `{"confidence", "class", "xyxy"}` or **Ultralytics** result-like. (ADASAlerts auto-adapts.)&#x20;
* **Geometric signals** (used by `main1.py`)

  * `homo_points` → pickled list of plane points `[x, y]` (meters or consistent units).
  * `lane_points` → pickled structure where `lane.points` is a polyline; converted to lists internally.
  * `prediction` → pickled list of (track\_id, cx, cy, w, h) future boxes in **image pixels**.&#x20;
* **Alerts**

  * `alert` → pickled `[blind_spot_alert, collision_alert]` dicts. (Downstream HMI can unpack and render.)&#x20;

## 3. Running `main.py` (ADASAlerts)

```bash
python main.py
```

What happens inside:

1. **Subscribes** to front/back images and detections; normalizes inputs.&#x20;
2. **Back view**: KLT features sampled only in **left/right thirds** → motion vectors → **blind-spot sides** (`blind_left`, `blind_right`). Tune with:

   * `klt_scale`, `klt_every`, `min_pts`, `prop_thr`, `redetect_every`, `flow_min_pix`.&#x20;
3. **Front view**: forward collision if either

   * bbox height fraction ≥ `fc_height_frac`, or
   * bbox area ratio ≥ class-need within a soft center band.&#x20;
4. **Back view**: rear collision if central-lane bbox area ratio ≥ class-need.&#x20;
5. **Shows** three windows: `Front View`, `Back View`, `ADAS Alert`. Press **ESC** to quit.&#x20;

**Minimal example for a custom detector feed** (dict style):

```python
# somewhere in your detector process
det_msg = [
  {"confidence": 0.82, "class": 2, "xyxy": [x1,y1,x2,y2]},   # 'car'
  {"confidence": 0.66, "class": 1, "xyxy": [x1,y1,x2,y2]},   # 'bicycle'
]
wire = _data.Data(); wire.data = pickle.dumps(det_msg)
pub = ProtoPublisher("front_object_detection", _data.Data)
pub.send(wire)
```

## 4. Running `main1.py` (AlertsRunner)

```bash
python main1.py
```

What happens inside:

1. Subscribes to `homo_points`, `lane_points`, `prediction`; each callback **unpickles** and saves.&#x20;
2. On each `alerts()` call:

   * If predictions exist, call `CollisionAlert.bbox_intersects_circle(...)` on the **first** non-None future box. (You can iterate all.)
   * Call `BlindSpotDetection.check_proximity_alert(self.points)` using the **homography-plane points**.
   * Call `LaneAssit.check_lane_alert(...)` with current lanes.
   * **Publish** `[blind_spot_alert, collision_alert]` to `alert`.&#x20;

**Feeding homography points** (producer example):

```python
# After masking/lowest-point pick per instance, project with H:
H = load_homography_from_yaml("homography.yaml")
pt_img = np.array([u, v])                 # pixel
pt_plane = apply_homography_to_point(pt_img, H)  # plane [x, y]
points = [pt_plane.tolist(), ...]
wire = _data.Data(); wire.data = pickle.dumps(points)
ProtoPublisher("homo_points", _data.Data).send(wire)
```



## 5. Tuning cheat-sheet

* **Forward collision** (front):

  * More sensitive: lower `fc_height_frac`, increase `fc_center_frac`, reduce per-class area needs.
  * Less sensitive: raise `fc_height_frac`, narrow `fc_center_frac`, increase area needs.&#x20;
* **Rear collision** (back):

  * Adjust per-class area thresholds and ensure your back detector boxes are stable in the **center lane** region.&#x20;
* **Blind-spot** (back + flow):

  * Lower **budget**: increase `klt_every`, reduce `max_corners_per_side`, raise `flow_min_pix`.
  * Lower **false negatives**: increase `min_pts`, lower `flow_min_pix`, slightly raise `prop_thr`.&#x20;
* **Proximity plane thresholds** (AlertsRunner path):

  * `BlindSpotDetection.x_threshold`, `z_threshold` assume **plane units**; re-calibrate after homography so that **1 unit ≈ 1 m** (or document your scale).&#x20;

## 6. Common pitfalls

* **Mixing spaces**: don’t feed pixel bboxes to `check_proximity_alert` (expects plane points). Use `bbox_intersects_circle` for pixel-space hit tests instead.
* **UYVY shape**: ensure the back buffer is exactly `1080*1920*2` bytes before reshaping.&#x20;
* **Ultralytics objects**: if you send native results, keep `.boxes.xyxy`, `.boxes.cls`, `.boxes.conf` available; the adapter will read them.&#x20;

## 7. Extending the system

* Swap detectors freely (segmenters, trackers) as long as you publish **either** the dict format **or** an Ultralytics-like object. The adapter will normalize.&#x20;
* Add **class-specific** closeness rules by filling `ref_size`/`ref_size_ids` in the `ADASAlerts` constructor.&#x20;
* To output **GPIO/NeoPixel** hardware cues, add a small publisher in `_draw_and_show()` or in the place where you compute `bs/fc/bc`. (You already have the state booleans.)

---

