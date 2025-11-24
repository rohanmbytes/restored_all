# YOLO + UKF Tracking & Future Prediction — Detailed README

This README covers two closely related components:

1. **Standalone YOLO+UKF Tracker with 2‑second future collision check** (writes annotated video)
2. **eCAL-based Predictor**: subscribes to detection/track-ID messages, maintains a UKF per track, and publishes **future bounding box predictions** for **front** and **back** cameras

Both use the same Unscented Kalman Filter (**UKFBoundingBox**) to estimate current box state and to predict future boxes.

---

## 0) Quick Demo Checklist

* Python ≥ 3.8
* GPU optional (recommended if you run YOLO detection on live/video)
* Install dependencies (see §1)
* Have a test video at `video_path` (or a live camera source)
* (For eCAL pipeline) eCAL is installed and the proto schema is available

---

## 1) Installation & Dependencies

### Core Python packages

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install numpy opencv-python ultralytics
```

> **Ultralytics/YOLOv8** pulls PyTorch automatically (CPU by default). For CUDA, install a CUDA-enabled PyTorch matched to your driver.

### eCAL + Protobuf (for §4 pipeline)

* Install eCAL following your OS guide (Linux recommended)
* Ensure Python bindings are available: `pip install pyecal5` (package name can vary by distro)
* Your repo appears to use:

  * `ecal.core.core` and `ecal.core.publisher/subscriber`
  * The message schema `proto_messages.schemas.proto.data_pb2` with a message type named **`Data`** containing a **`bytes data`** field

---

## 2) UKFBoundingBox — Model & API

### 2.1 State & Measurements

* **State (n\_x = 8):**
  `x = [cx, cy, vx, vy, w, h, vw, vh]`

  * `(cx, cy)`: box center
  * `(vx, vy)`: center velocity
  * `(w, h)`: width & height
  * `(vw, vh)`: width & height rate of change

* **Measurement (n\_z = 4):**
  `z = [cx, cy, w, h]`

### 2.2 Process / Motion Model (per-sigma-point)

For a step Δt:

```
cx' = cx + vx * Δt
cy' = cy + vy * Δt
vx' = vx
vy' = vy
w'  = w  + vw * Δt
h'  = h  + vh * Δt
vw' = vw
vh' = vh
```

### 2.3 Measurement Model

From state to measurement space:

```
[z_cx, z_cy, z_w, z_h] = [cx, cy, w, h]
```

### 2.4 Noise & Covariance

* **Process noise** `Q = σ_p^2 * I`  (tunable; defaults use `process_noise_std`)
* **Measurement noise** `R = σ_m^2 * I`  (tunable; defaults use `measurement_noise_std`)
* Initial covariance `P` is typically large (e.g., `100 * I`) to reflect initial uncertainty

### 2.5 API Summary

* `set_initial_state(x_init)`
* `set_initial_covariance(P_init)`
* `predict(dt=None)`
* `update(z)`
* `get_bbox_estimate() -> [cx, cy, w, h]`
* `predict_for_duration(duration) -> [cx_f, cy_f, w_f, h_f]` (one-shot future prediction that does **not** mutate the filter’s live state)

---

## 3) Script A — Standalone YOLO + UKF + Future Collision Check

**File summary:**

* Loads `yolov8n.pt`
* Runs `model.track(..., tracker="bytetrack.yaml")` to get per-object IDs
* Maintains a `UKFBoundingBox` per **track\_id**
* Predicts **2 seconds** into the future; checks intersection with a small **circle at the bottom-center** of the frame (configurable)
* Writes annotated video to `tracked_output.mp4`

### 3.1 Configuration Highlights

```python
video_path = "/home/ubuntu/Nehal/test_gen.mp4"
FUTURE_SECS = 2.0
RADIUS = 30.0
classes=[2, 3, 5, 7]  # COCO: car, motorcycle, bus, truck (tweak as needed)
```

### 3.2 Missing Helper: `bbox_intersects_circle` (Add this)

In the provided script, a function `bbox_intersects_circle(...)` is **referenced** but **not defined**. Use this minimal geometry helper:

```python
def bbox_intersects_circle(cx, cy, w, h, cx_c, cy_c, radius):
    """Axis-aligned bbox-circle intersection.
    (cx,cy,w,h): bbox center/size; (cx_c,cy_c): circle center; radius: circle radius.
    """
    x1, y1 = cx - w/2.0, cy - h/2.0
    x2, y2 = cx + w/2.0, cy + h/2.0

    # clamp circle center to bbox to find closest point
    closest_x = min(max(cx_c, x1), x2)
    closest_y = min(max(cy_c, y1), y2)

    dx = closest_x - cx_c
    dy = closest_y - cy_c
    return (dx*dx + dy*dy) <= (radius*radius)
```

> If your camera geometry is known, you can replace this with a perspective-aware check (e.g., project circle ROI into image or use a ground-plane polygon).

### 3.3 Output

* Logs to stdout when a 2s future box intersects the circle
* Draws:

  * **Green** rectangle: raw YOLO detection
  * **Blue** rectangle: UKF current estimate
  * Text label `ID:<track_id> [FUTURE->INTERSECT]` if the 2s forecast hits the circle
* Saves `tracked_output.mp4`

### 3.4 Performance Tips

* Prefer `yolov8n.pt` (nano) or your quantized custom model
* Lower input resolution or downscale frames before inference
* On Jetson/edge devices, convert to TensorRT or use Ultralytics export pipelines

---

## 4) Script B — eCAL-Based Future Prediction Service

**High-level flow:**

```
(front/back detector)  --(Proto Data: pickled detections+ids)-->  Predicter
Predicter: maintains UKFs per track_id, updates w/ measurements, predicts FUTURE_SECS ahead
Predicter  --(Proto Data: pickled predictions)-->  [downstream consumers]
```

### 4.1 eCAL Topics (as used in code)

* **Subscribers** (input from detectors):

  * `front_object_detection_ids`
  * `back_object_detection_ids`

  Each message’s payload is a **pickle** of **Ultralytics `results`-like object** or an **intermediate structure** containing `boxes.xyxy` and `boxes.id`.

* **Publishers** (output predictions for consumers):

  * `prediction_front`
  * `prediction_back`

  Payload: `pickle.dumps(predictions)` where:

  ```python
  predictions = [
    (track_id, cx_future, cy_future, w_future, h_future),
    ...
  ]
  ```

> Message container is `proto_messages.schemas.proto.data_pb2.Data` with field `bytes data` (inferred from code). The actual `.proto` is assumed to be available in your repo.

### 4.2 Predicter Class

* Holds two UKF registries:

  * `self.trackers_front: Dict[track_id, UKFBoundingBox]`
  * `self.trackers_back:  Dict[track_id, UKFBoundingBox]`
* Two callbacks:

  * `front_bb_ids_callback` → calls `_process_and_publish(...)` for **front**
  * `back_bb_ids_callback`  → calls `_process_and_publish(...)` for **back**
* `_process_and_publish(results, trackers, publisher)`:

  1. For each detection: compute measurement `z = [cx, cy, w, h]`
  2. Create/reuse UKF, `predict(dt)`, then `update(z)`
  3. `predict_for_duration(self.future_secs)` → `(cx_f, cy_f, w_f, h_f)`
  4. Collect list of `(track_id, cx_f, cy_f, w_f, h_f)` and publish as a pickled payload

### 4.3 Running the Predictor Node

```bash
python prediction_receiver.py
```

* Ensure eCAL core is initialized once per process (already handled):

  ```python
  ecal_core.initialize(sys.argv, "prediction Receiver")
  ```
* Make sure **front/back detector** nodes are running and publishing to the subscribed topics.

### 4.4 Notes on Data Contracts & Safety

* **Pickle caution**: only unpickle data from trusted producers. If you need cross-language safety or security, switch to a structured schema (e.g., Proto messages with repeated fields for boxes and ids) instead of pickle.
* Ensure all components agree on **coordinate frames** and **image resolution**. If sources differ, your UKF measurements will drift or be inconsistent.

---

## 5) Tuning Guide

* **`process_noise_std`** (default 0.4 in eCAL node / 0.2 in example):

  * ↑ if motion is erratic or camera is shaky (smoother updates but more spread)
  * ↓ if motion is smooth and you want tighter predictions

* **`measurement_noise_std`** (default 1.0):

  * ↑ if detector box jitter is high
  * ↓ if detections are stable

* **Δt (`dt`)**:

  * Derive from actual FPS. In the YOLO script we read video FPS; in eCAL node it’s hard-coded to `1/30`. Match this to your real pipeline rate.

* **Future horizon (`future_secs`)**:

  * Start with 1–2 s; longer horizons amplify model error unless you incorporate acceleration or a scene model.

* **Model extensions (optional)**:

  * Add acceleration terms to state (ax, ay) and/or use constant-acceleration process model
  * Model width/height dynamics based on depth or perspective instead of a free `vw, vh`

---

## 6) Integration Tips

* **Downstream consumers**:

  * Subscribe to `prediction_front` / `prediction_back`
  * Unpickle the payload to get per-track predicted boxes
  * Use these predictions for **risk scoring**, **time-to-arrival** to a hazardous ROI, or **early warning** logic

* **Shared IDs**:

  * The reliability of predictions depends on stable `track_id`s from your upstream tracker (e.g., ByteTrack). If IDs frequently switch, consider ID smoothing or re-association.

* **Multi-camera**:

  * Keep separate UKF pools per camera as you already do
  * If you need fusion, transform boxes into a common frame (homography or 3D) before combining

---

## 7) Troubleshooting

* **Nothing prints / no subscriptions firing**:

  * Confirm the upstream nodes publish to `front_object_detection_ids` / `back_object_detection_ids`
  * Use eCAL Monitor to verify traffic

* **`ImportError: No module named ultralytics`**:

  * `pip install ultralytics`

* **CUDA not used**:

  * Verify `torch.cuda.is_available()` in Python
  * Install the right CUDA-enabled PyTorch

* **Box flicker / zig-zagging predictions**:

  * Increase `measurement_noise_std` slightly
  * Ensure `dt` matches actual frame cadence

* **Future box size looks wrong**:

  * The current model uses a **constant-size-rate** (`vw, vh`). If your camera is stationary and objects approach the camera, consider modeling `h` (and `w`) as functions of vertical position or depth, or switch to a perspective/3D-aware model.

---

## 8) Minimal Reference Snippets

### 8.1 One-time UKF creation per track

```python
if track_id not in trackers:
    ukf = UKFBoundingBox(dt=dt, process_noise_std=0.4, measurement_noise_std=1.0)
    ukf.set_initial_state([cx, cy, 0, 0, w, h, 0, 0])
    ukf.set_initial_covariance(np.eye(8) * 100.0)
    trackers[track_id] = ukf
else:
    trackers[track_id].predict(dt=dt)

trackers[track_id].update(np.array([cx, cy, w, h]))
```

### 8.2 Future prediction (non-destructive)

```python
cx_f, cy_f, w_f, h_f = trackers[track_id].predict_for_duration(FUTURE_SECS)
```

### 8.3 eCAL publish

```python
buf = pickle.dumps(predictions)  # list of tuples
msg = _data.Data()
msg.data = buf
publisher.send(msg)
```

---

## 9) Roadmap Ideas

* Replace pickle payloads with dedicated Proto messages
* Add class filters & confidences to the prediction payload
* Add acceleration to motion model, or learn a motion prior (CV/CVA/IMM)
* Plug in a ground-plane polygon instead of a circle for risk zones
* Add per-class dynamics (e.g., different process noise for buses vs bikes)

---

## 10) License & Credits

* YOLOv8 (Ultralytics)
* eCAL (Continental)
* OpenCV & NumPy

