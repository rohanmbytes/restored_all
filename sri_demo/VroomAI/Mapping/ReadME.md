



# BYTES ADAS – Depth → 3D Point Cloud → BEV

## Technical README with Annotated Code (KT Reference)

This document explains:

1. How depth maps are converted to 3D point clouds
2. How we scale/align coordinates across modules
3. How eCAL publishers/subscribers are wired
4. How homography is used for 2D ground-plane projection
5. How the BEV map is created

> Note: Code blocks below mirror the structure of your scripts (`depth_to_pointcloud.py`, `npy_to_ply.py`, `homography.py`, `main.py`, `mapping_0.1.py`). They include defensive checks and comments interns should follow when editing.

---

## 1) eCAL: Minimal Publisher / Subscriber Pattern

### 1.1 Subscriber (reads `depth`, `bounding_boxes`, etc.)

```python
import ecal.core.core as ecal_core
from ecal.core.subscriber import StringSubscriber
import pickle
import numpy as np

# Initialize eCAL (do this ONCE per process)
ecal_core.initialize([], "example_subscriber")

# --- Topic: depth ---
def on_depth(topic_name, msg, time_):
    # eCAL StringSubscriber gives us .data (bytes)
    depth_numpy = pickle.loads(msg.data)  # expected: np.ndarray (H, W), float32
    assert isinstance(depth_numpy, np.ndarray), "Depth must be numpy array"
    assert depth_numpy.ndim == 2, "Depth must be HxW"
    # Use depth_numpy downstream...

depth_sub = StringSubscriber("depth")
depth_sub.set_callback(on_depth)

# --- Topic: bounding_boxes ---
def on_bboxes(topic_name, msg, time_):
    bboxes = pickle.loads(msg.data)  # expected: list of dicts with "box", "class", "confidence"
    # e.g. {"box": [x1, y1, x2, y2], "class": "car", "confidence": 0.92}
    assert isinstance(bboxes, list), "bboxes must be a list"
    # Use bboxes downstream...

bbox_sub = StringSubscriber("bounding_boxes")
bbox_sub.set_callback(on_bboxes)

# Main loop (keep the process alive to receive messages)
try:
    while ecal_core.ok():
        ecal_core.sleep_micros(100_000)  # 100ms
finally:
    ecal_core.finalize()
```

**Key points**

* We **initialize eCAL once** per process.
* We **unpickle** payloads to recover NumPy arrays / Python lists.
* Validate shapes and types **early** (asserts help interns catch mismatches immediately).

---

### 1.2 Publisher (writes `3d_bounding_points`, `homo_points`, etc.)

```python
import ecal.core.core as ecal_core
from ecal.core.publisher import StringPublisher
import pickle

ecal_core.initialize([], "example_publisher")
pub_points3d = StringPublisher("3d_bounding_points")

# Prepare payload (list of detections with 3D info)
payload = [
    {
        "class": "car",
        "confidence": 0.91,
        "pixel": [u, v],           # int, int
        "depth": float(d),         # meters
        "coord_3d": [float(X), float(Y), float(Z)]
    }
    # ... one entry per detected object
]

pub_points3d.send(pickle.dumps(payload))
ecal_core.finalize()
```

**Key points**

* **Use simple Python structures** (list/dict/ndarray) → pickle them.
* Keep topic names consistent across modules.

---

## 2) Depth → 3D Point Cloud (Full-frame back-projection)

Used in `depth_to_pointcloud.py` (and conceptually throughout).

```python
import numpy as np
import open3d as o3d

def depth_to_pointcloud(depth: np.ndarray, fx, fy, cx, cy, scale=1.0):
    """
    depth: np.ndarray(H, W), depth units need scale -> meters (e.g., mm * 0.001)
    fx, fy, cx, cy: camera intrinsics
    returns: Open3D point cloud (o3d.geometry.PointCloud)
    """
    assert depth.ndim == 2, "depth must be HxW"
    H, W = depth.shape

    # Convert to meters if needed
    z = depth.astype(np.float32) * float(scale)     # shape (H, W)

    # Generate grid of pixel coordinates (u,v)
    u = np.tile(np.arange(W), (H, 1))               # shape (H, W)
    v = np.tile(np.arange(H).reshape(-1, 1), (1, W))# shape (H, W)

    # Mask invalid (<=0) depth pixels
    valid = z > 0.0

    # Back-project: X = (u - cx)*Z/fx, Y = (v - cy)*Z/fy, Z = depth
    X = (u[valid] - cx) * z[valid] / fx
    Y = (v[valid] - cy) * z[valid] / fy
    Z = z[valid]

    # Stack to Nx3 and build Open3D cloud
    pts = np.vstack((X, Y, Z)).T                    # (N, 3)
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    return pcd

# Example usage:
# depth = cv2.imread("data/depth.png", cv2.IMREAD_UNCHANGED)  # e.g., uint16
# pcd = depth_to_pointcloud(depth, fx, fy, cx, cy, scale=0.001)
# o3d.io.write_point_cloud("output_pointcloud.ply", pcd)
```

**Why this works**

* A pinhole camera projects 3D → 2D. We invert it using intrinsics to get **3D from 2D+depth**.
* `scale` converts hardware depth units (e.g., millimeters) to meters.

---

## 3) Per-object Point Cloud (BBox → crop depth → 3D)

Used in `npy_to_ply.py` and `main.py`.

```python
import numpy as np

def scale_bbox(box, rgb_size, depth_size):
    """
    Scale bbox from RGB resolution to depth resolution.
    box: [x1, y1, x2, y2]
    rgb_size: (W_rgb, H_rgb)
    depth_size: (W_d, H_d)
    """
    (W_rgb, H_rgb) = rgb_size
    (W_d, H_d) = depth_size
    sx = W_d / float(W_rgb)
    sy = H_d / float(H_rgb)
    x1, y1, x2, y2 = box
    return [int(x1*sx), int(y1*sy), int(x2*sx), int(y2*sy)]

def min_depth_in_bbox(depth, box_scaled):
    """
    Return (u, v, d) of the min positive depth inside the bbox.
    depth: HxW float32 (meters or scaled consistently)
    """
    x1, y1, x2, y2 = [max(0, v) for v in box_scaled]
    x1, y1 = min(x1, depth.shape[1]-1), min(y1, depth.shape[0]-1)
    x2, y2 = min(x2, depth.shape[1]-1), min(y2, depth.shape[0]-1)

    crop = depth[y1:y2+1, x1:x2+1]
    if crop.size == 0:
        return None

    # Mask invalid
    valid = crop > 0.0
    if not np.any(valid):
        return None

    # Find min positive depth & its location in the crop
    d = np.min(crop[valid])
    pos = np.argwhere(crop == d)[0]        # first occurrence
    v_rel, u_rel = int(pos[0]), int(pos[1])
    u, v = x1 + u_rel, y1 + v_rel
    return u, v, float(d)

def pixel_to_3d(u, v, d, fx, fy, cx, cy):
    X = (u - cx) * d / fx
    Y = (v - cy) * d / fy
    Z = d
    return float(X), float(Y), float(Z)
```

**Flow**

1. Scale bbox from RGB→Depth size.
2. Take the **min positive depth** inside the box.
3. Back-project that pixel to 3D → **object anchor point**.
4. (Optional) For denser per-object clouds, sample all valid pixels in the bbox.

---

## 4) Lanes & Free-space → 3D

Used in `npy_to_ply.py` and `mapping_0.1.py`.

```python
def points2d_to_3d(points_px, depth, fx, fy, cx, cy):
    """
    points_px: Nx2 array of pixel coords (float or int)
    depth: HxW array (meters)
    returns: Nx3 array of 3D points (skipping invalids)
    """
    out = []
    H, W = depth.shape
    for (u, v) in points_px:
        u_i = int(round(u))
        v_i = int(round(v))
        if not (0 <= u_i < W and 0 <= v_i < H):
            continue
        d = float(depth[v_i, u_i])
        if d <= 0.0:
            continue
        X = (u_i - cx) * d / fx
        Y = (v_i - cy) * d / fy
        Z = d
        out.append([X, Y, Z])
    return np.array(out, dtype=np.float32)
```

**Typical sources**

* **Lanes**: polylines (arrays of pixel coordinates).
* **Free-space**: polygon edges or dense points.
* Resulting 3D points can be rendered in BEV or exported for map building.

---

## 5) Homography: 2D Image Plane → 2D Ground Plane

Used in `homography.py` and optionally in `mapping_0.1.py`.

```python
import yaml
import numpy as np

def load_homography_from_yaml(path):
    """
    YAML format:
    homography:
      - [h11, h12, h13]
      - [h21, h22, h23]
      - [h31, h32, h33]
    """
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    H = np.array(data["homography"], dtype=np.float64).reshape(3,3)
    return H

def apply_homography_point(pt, H):
    """pt: (x, y) in image px → returns (x', y') on ground plane (arbitrary units)"""
    x, y = float(pt[0]), float(pt[1])
    vec = np.array([x, y, 1.0], dtype=np.float64)
    uvw = H @ vec                     # matrix multiply
    if uvw[2] == 0:
        return None
    xp = uvw[0] / uvw[2]
    yp = uvw[1] / uvw[2]
    return float(xp), float(yp)
```

**When to use**

* If you want a **fast 2D projection** (no depth), homography maps image pixels to ground-plane coordinates (works best when assumptions hold: flat ground, known camera pose).

---

## 6) Object 3D Publisher (`main.py` pattern)

This is the **core logic** that reads `depth` + `bounding_boxes`, finds the closest point per bbox, and publishes a clean 3D summary.

```python
import ecal.core.core as ecal_core
from ecal.core.subscriber import StringSubscriber
from ecal.core.publisher import StringPublisher
import pickle
import numpy as np

# Camera intrinsics (REPLACE with calibrated values)
FX, FY = 900.0, 900.0
CX, CY = 640.0, 360.0

# Resolutions (for scaling bbox RGB→Depth)
RGB_SIZE = (1280, 720)       # (W, H) from your detector
DEPTH_SIZE = (640, 192)      # (W, H) from your depth producer

depth_buf = None
bboxes_buf = None

def on_depth(_, msg, __):
    global depth_buf
    depth_buf = pickle.loads(msg.data)    # expected: float32 meters, HxW
    assert depth_buf.shape == (DEPTH_SIZE[1], DEPTH_SIZE[0])

def on_bboxes(_, msg, __):
    global bboxes_buf
    bboxes_buf = pickle.loads(msg.data)   # list of dicts

def scale_bbox(box):
    W_rgb, H_rgb = RGB_SIZE
    W_d, H_d = DEPTH_SIZE
    sx, sy = W_d / W_rgb, H_d / H_rgb
    x1, y1, x2, y2 = box
    return [int(x1*sx), int(y1*sy), int(x2*sx), int(y2*sy)]

def min_depth_in_bbox(depth, box_s):
    x1, y1, x2, y2 = box_s
    x1 = max(0, min(x1, depth.shape[1]-1))
    x2 = max(0, min(x2, depth.shape[1]-1))
    y1 = max(0, min(y1, depth.shape[0]-1))
    y2 = max(0, min(y2, depth.shape[0]-1))
    crop = depth[y1:y2+1, x1:x2+1]
    if crop.size == 0: return None
    valid = crop > 0
    if not np.any(valid): return None
    d = np.min(crop[valid])
    v_rel, u_rel = np.argwhere(crop == d)[0]
    return (x1+u_rel, y1+v_rel, float(d))

def pixel_to_3d(u, v, d):
    X = (u - CX) * d / FX
    Y = (v - CY) * d / FY
    Z = d
    return float(X), float(Y), float(Z)

# Init
ecal_core.initialize([], "bbox_min_depth_to_3d_publisher")
sub_depth = StringSubscriber("depth");           sub_depth.set_callback(on_depth)
sub_boxes = StringSubscriber("bounding_boxes");  sub_boxes.set_callback(on_bboxes)
pub_points = StringPublisher("3d_bounding_points")

try:
    while ecal_core.ok():
        if depth_buf is None or bboxes_buf is None:
            ecal_core.sleep_micros(50_000)
            continue

        out = []
        for det in bboxes_buf:
            box = det.get("box", None)
            if not box: continue
            box_s = scale_bbox(box)
            px = min_depth_in_bbox(depth_buf, box_s)
            if px is None: continue
            u, v, d = px
            X, Y, Z = pixel_to_3d(u, v, d)
            out.append({
                "class": det.get("class", None),
                "confidence": float(det.get("confidence", 0.0)),
                "pixel": [int(u), int(v)],
                "depth": float(d),
                "coord_3d": [X, Y, Z],
            })

        pub_points.send(pickle.dumps(out))
        ecal_core.sleep_micros(50000)
finally:
    ecal_core.finalize()
```

**What  must check**

* **Intrinsics** are real (FX, FY, CX, CY).
* **DEPTH\_SIZE** matches the actual `depth` producer.
* **RGB\_SIZE** matches the detector input size.
* Depth units must already be in **meters** or scaled accordingly.

---

## 7) BEV Mapping (`mapping_0.1.py` pattern)

Consumes multiple topics and renders a simple **top-down map**.

```python
import cv2
import numpy as np
import os, time, pickle
import ecal.core.core as ecal_core
from ecal.core.subscriber import StringSubscriber

# Canvas parameters (pixels); BEV resolution and scale
BEV_W, BEV_H = 800, 1200
M_PER_PX = 0.05  # 5 cm per pixel (tune to your scene)

out_dir = "../output_map"
os.makedirs(out_dir, exist_ok=True)

# Buffers
depth_buf = None
low_points_buf = None      # e.g., bounding boxes or reduced points
lanes_buf = None
freespace_buf = None
ids_buf = None

def on_depth(_, msg, __):
    global depth_buf
    depth_buf = pickle.loads(msg.data)  # HxW float32

def on_low_points(_, msg, __):
    global low_points_buf
    low_points_buf = pickle.loads(msg.data)

def on_lanes(_, msg, __):
    global lanes_buf
    lanes_buf = pickle.loads(msg.data)

def on_freespace(_, msg, __):
    global freespace_buf
    freespace_buf = pickle.loads(msg.data)

def on_ids(_, msg, __):
    global ids_buf
    ids_buf = pickle.loads(msg.data)

# Simple BEV projection from camera 3D to top-down image:
# Assume X right, Z forward (camera coords) → map to BEV X,Y
def project_to_bev(X, Z, center=(BEV_W//2, BEV_H-50)):
    cx, cy = center
    u = int(cx + X / M_PER_PX)   # right is +X
    v = int(cy - Z / M_PER_PX)   # forward is -Z (upwards on canvas)
    return u, v

# Init subscribers
ecal_core.initialize([], "bev_visualizer")
StringSubscriber("depth").set_callback(on_depth)
StringSubscriber("low_points").set_callback(on_low_points)
StringSubscriber("lane_detection").set_callback(on_lanes)
StringSubscriber("free_space").set_callback(on_freespace)
StringSubscriber("ids").set_callback(on_ids)

idx = 0
try:
    while ecal_core.ok():
        canvas = np.zeros((BEV_H, BEV_W, 3), dtype=np.uint8)

        # Example: if you have 3D points for objects (e.g., from main.py), draw them
        # Suppose low_points_buf is a list of dicts with {"coord_3d":[X,Y,Z], ...}
        if low_points_buf:
            for det in low_points_buf:
                c3d = det.get("coord_3d", None)
                if c3d is None: continue
                X, Y, Z = c3d
                u, v = project_to_bev(X, Z)
                cv2.circle(canvas, (u, v), 3, (0,255,0), -1)

        # Save frame for offline inspection
        out_path = os.path.join(out_dir, f"Path_Visualization_{idx:06d}.png")
        cv2.imwrite(out_path, canvas)
        idx += 1
        ecal_core.sleep_micros(100000)  # 10 FPS
finally:
    ecal_core.finalize()
```

**Notes**

* You can augment this with **lanes/freespace** (converted to 3D first), then project to BEV.
* Set **M\_PER\_PX** and canvas size to match your scene scale.

---

## 8) Data Contracts (I/O Schemas)

* **`depth` (subscriber)**: `np.ndarray(H, W)` float32, meters (or mm + scale)
* **`bounding_boxes` (subscriber)**:

  ```python
  [{"box":[x1,y1,x2,y2], "class":"bike", "confidence":0.87}, ...]
  ```
* **`lane_detection` (subscriber)**: list of `[x_arr, y_arr]` arrays in pixel coords
* **`free_space` (subscriber)**: `np.ndarray(N, 2)` (pixel coords)
* **`ids` (subscriber)**: `{track_id: (cx, cy), ...}` (pixel centers)
* **`3d_bounding_points` (publisher)**:

  ```python
  [{"class":"bike", "confidence":0.87, "pixel":[u,v], "depth":d, "coord_3d":[X,Y,Z]}, ...]
  ```
* **`homo_points` (publisher)** *(optional)*: list of homography-projected 2D points

---
Got it 👍 — let’s keep it **super simple** for the interns.
You don’t need to re-explain math, just instruct them to **import and call** the functions.

Here’s the README-style note you can drop in:

---

## Using Homography (instead of `pixel_to_3d`)

If you want to use **homography projection** instead of full depth back-projection, just do this:

```python
from homography import load_homography_from_yaml, apply_homography_to_point

# Load homography matrix once (from YAML)
H = load_homography_from_yaml("calibration/homography.yaml")

# Example: project a pixel point (u, v)
u, v = 320, 240
x_ground, y_ground = apply_homography_to_point((u, v), H)
```

That’s it — just replace any call like:

```python
X, Y, Z = pixel_to_3d(u, v, d, fx, fy, cx, cy)
```

with:

```python
X, Y = apply_homography_to_point((u, v), H)
```

---

Do you want me to **edit your full README** so every place that shows `pixel_to_3d` also has a “(or use homography import)” line?


## 9) Validation & Debug Checklist

* **Intrinsics**: replace placeholders with calibrated `(fx, fy, cx, cy)`.
* **Unit scale**: ensure depth → meters.
* **Resolutions**: scale bboxes if RGB and depth sizes differ.
* **Sanity test**: run `depth_to_pointcloud.py` on a known scene → inspect `.ply`.
* **eCAL monitor**: verify all topics are live and payload sizes look correct.
* **BEV**: adjust `M_PER_PX`, canvas origin, and orientations to match your coordinate conventions.

---

## 10) Common Pitfalls

* Using **wrong intrinsics** → distorted geometry.
* **Not scaling** bboxes to depth resolution → sampling wrong pixels.
* Treating **mm as meters** (or vice versa) → Z values 1000× off.
* Publishing **non-picklable payloads** → decoding errors downstream.
* Drawing BEV with **inverted axes** → objects appear behind instead of ahead.

---

## 11) Extensions / Future Suggestions

* Move intrinsics, resolutions, and topic names into a **YAML config**.
* Add **argparse** flags to all scripts (input paths, topics, intrinsics).
* Add **colored** point clouds (sample RGB for each point).
* Introduce **voxel downsampling** in object clouds (Open3D) to reduce density.
* Add **unit tests** for projection, scaling, and min-depth selection.
* Offer **ROS2 bridge** for portability if needed.

---
