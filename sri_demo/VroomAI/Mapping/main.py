

# =============================================
# NEW FILE: bbox_min_depth_to_3d_publisher.py (Commented)
# =============================================
# Purpose: Subscribe to a depth map and 2D bounding boxes, find the closest
# (minimum-depth) pixel inside each box, back-project it to 3D using pinhole
# intrinsics, and publish a list of 3D points over eCAL.
#
# What this adds over your original:
# - Line-by-line comments and callouts for likely bugs.
# - Optional scaling of bboxes if RGB/depth resolutions differ.
# - Guard rails for uninitialized attributes and empty data.
# - Optional rate limiting and buffer clearing to avoid re-publishing duplicates.
# - Single eCAL initialize (recommended).
# =============================================

import open3d as o3d               # (Not used here; you can remove if unused)
import numpy as np
import argparse                     # (CLI parsing placeholder if you want to add flags)
import matplotlib.pyplot as plt     # (Not used; safe to remove)
import time
import cv2                          # Only used if you add debug viz
from depthmap_tools import npy_to_ply  # (Not used in this snippet; safe to remove)
import ecal.core.core as ecal_core
from ecal.core.publisher import ProtoPublisher
from ecal.core.subscriber import ProtoSubscriber
import pathlib as Path
import pickle
import os, sys

# Make sure we can import generated protobuf code & project modules.
sys.path.append(str(Path.Path(__file__).absolute().parent.parent) + "/")
import proto_messages.schemas.proto.data_pb2 as _data

# -----------------------------
# eCAL Init & Publisher
# -----------------------------
ec     = ecal_core  # alias for brevity

# Initialize eCAL ONCE per process. (Your original file called it twice.)
ec.initialize(sys.argv, "Mapping_publisher")

# Publisher that will send a pickled Python list of dicts via _data.Data
pub_3dpoint = ProtoPublisher("3d_bounding_points", _data.Data)

# -----------------------------
# Math helpers
# -----------------------------

def pixel_to_3d(u, v, depth, fx, fy, cx, cy):
    """Back-project pixel (u,v,depth) → camera-frame (X,Y,Z). Depth in meters.
    Returns (X,Y,Z) or (None,None,None) if invalid."""
    if depth is None or depth <= 0:
        return (None, None, None)
    X = (u - cx) * depth / fx
    Y = (v - cy) * depth / fy
    Z = depth
    return (X, Y, Z)


def get_closest_point_in_bbox(depth_map, bbox):
    """
    Given a depth map and bbox [x1,y1,x2,y2] in depth-map pixels, return
    (closest_x, closest_y, min_depth). If invalid, returns (None, None, None).
    NOTE: If your depth has 0 for missing, you may want to mask out zeros
    before taking min.
    """
    x1, y1, x2, y2 = map(int, bbox)
    h, w = depth_map.shape
    x1 = max(0, min(w - 1, x1))
    x2 = max(0, min(w - 1, x2))
    y1 = max(0, min(h - 1, y1))
    y2 = max(0, min(h - 1, y2))
    if x2 <= x1 or y2 <= y1:
        return (None, None, None)

    sub_depth = depth_map[y1:y2, x1:x2]
    if sub_depth.size == 0:
        return (None, None, None)

    # Optional: ignore zeros/NaNs by masking
    valid_mask = (sub_depth > 0) & np.isfinite(sub_depth)
    if not np.any(valid_mask):
        return (None, None, None)

    # Find minimum positive depth
    min_val = np.min(sub_depth[valid_mask])
    min_idx = np.argmin(np.where(valid_mask, sub_depth, np.inf))
    min_row, min_col = np.unravel_index(min_idx, sub_depth.shape)

    closest_y = y1 + min_row
    closest_x = x1 + min_col
    return (closest_x, closest_y, float(min_val))


# -----------------------------
# Core Processor
# -----------------------------
class PointCloudProcessor:
    def __init__(self, fx, fy, cx, cy, depth_size=None, rgb_size=None,
                 obstacle_distance=10.0, visualize=False, publish_rate_hz=20.0,
                 clear_buffer_after_publish=True):
        """
        fx,fy,cx,cy: camera intrinsics for the DEPTH map frame.
        depth_size: (w,h) of depth map; used for scaling bboxes if needed.
        rgb_size: (w,h) of RGB frame that produced the bboxes; if provided and
                  different from depth_size, bboxes will be scaled to depth.
        publish_rate_hz: throttling for publisher loop.
        clear_buffer_after_publish: if True, clear accumulated points after send.
        """
        # Subscribers
        self.sub_depth = ProtoSubscriber("depth", _data.Data)
        self.sub_depth.set_callback(self._on_depth)

        self.sub_boxes = ProtoSubscriber("bounding_boxes", _data.Data)
        self.sub_boxes.set_callback(self._on_boxes)

        # State
        self.depth_map = None
        self.bounding_boxes = []
        self.bbox_3d_points = []

        # Camera & geometry
        self.fx, self.fy, self.cx, self.cy = fx, fy, cx, cy
        self.depth_size = depth_size   # e.g., (640, 192)
        self.rgb_size = rgb_size       # e.g., (1280, 720)

        # Behavior
        self.visualize = visualize
        self.publish_dt = 1.0 / max(1e-3, publish_rate_hz)
        self.clear_buffer_after_publish = clear_buffer_after_publish

    def _scale_bbox_to_depth(self, bbox):
        """Scale bbox from RGB space to depth space if needed."""
        if self.depth_size is None or self.rgb_size is None:
            return bbox
        x1, y1, x2, y2 = bbox
        rgb_w, rgb_h = self.rgb_size
        dep_w, dep_h = self.depth_size
        sx = dep_w / float(rgb_w)
        sy = dep_h / float(rgb_h)
        return [x1 * sx, y1 * sy, x2 * sx, y2 * sy]

    # ---------- Callbacks ----------
    def _on_depth(self, topic_name, msg, ts):
        self.depth_map = pickle.loads(msg.data)

    def _on_boxes(self, topic_name, msg, ts):
        try:
            boxes = pickle.loads(msg.data)
        except Exception:
            return
        self.bounding_boxes = boxes or []

        if self.depth_map is None:
            return  # wait for depth

        for det in self.bounding_boxes:
            bbox = det.get("box")
            cls  = det.get("class")
            conf = det.get("confidence")
            if bbox is None:
                continue

            # Scale to depth resolution if provided
            bbox_depth = self._scale_bbox_to_depth(bbox)

            # Closest pixel inside bbox
            px, py, d = get_closest_point_in_bbox(self.depth_map, bbox_depth)
            if px is None:
                continue  # invalid bbox or no valid depth

            X, Y, Z = pixel_to_3d(px, py, d, self.fx, self.fy, self.cx, self.cy)
            if X is None:
                continue

            self.bbox_3d_points.append({
                "class": cls,
                "confidence": conf,
                "pixel": (int(px), int(py)),
                "depth": float(d),
                "3d_coord": (float(X), float(Y), float(Z))
            })

    # ---------- Publisher loop ----------
    def publish_loop(self):
        """Continuously publish accumulated 3D points at a fixed rate."""
        while True:
            t0 = time.time()

            data = self.bbox_3d_points
            if data:
                msg = _data.Data()
                msg.data = pickle.dumps(data)
                pub_3dpoint.send(msg)
                if self.clear_buffer_after_publish:
                    self.bbox_3d_points = []

            # Simple rate control
            elapsed = time.time() - t0
            sleep_for = max(0.0, self.publish_dt - elapsed)
            time.sleep(sleep_for)


# -----------------------------
# Main
# -----------------------------
if __name__ == '__main__':
    # If you have real intrinsics, use those; hard-coded K is just a placeholder.
    fx = 525.0; fy = 525.0; cx = 319.5; cy = 239.5

    # If your bboxes come from 1280×720 RGB and depth is 640×192, set sizes so scaling applies
    depth_size = (640, 192)
    rgb_size   = (1280, 720)

    proc = PointCloudProcessor(
        fx, fy, cx, cy,
        depth_size=depth_size,
        rgb_size=rgb_size,
        publish_rate_hz=20.0,
        clear_buffer_after_publish=True,
    )

    # Start publisher loop (blocks)
    proc.publish_loop()
