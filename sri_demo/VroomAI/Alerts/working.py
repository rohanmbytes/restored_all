#!/usr/bin/env python3
"""
ADASAlerts – cleaned & fixed

Key fixes
- Robust image decode for BOTH cams (UYVY bytes, BGR/RGB ndarray, or JPEG bytes)
- Proper topic separation: use camera_front / camera_back (configure your publishers!)
- No double eCAL initialization
- Correct blind-spot text (no left/right swap)
- Safer path handling & import de-dupes
- More defensive parsing for detection messages
"""

from __future__ import annotations

import os
import sys
import time
import pickle
from typing import Optional, Tuple, Dict, Any, Iterable

import numpy as np
import cv2 as cv

# 3p deps (present in your project)
from collections import deque, defaultdict  # noqa: F401  (kept if you use elsewhere)
try:
    import ecal.core.core as ecal_core
    from ecal.core.subscriber import ProtoSubscriber
    # from ecal.core.publisher import ProtoPublisher  # not used here
except Exception as _e:
    ecal_core = None
    ProtoSubscriber = None

# External modules from your repo (leave imports, even if unused by this class)
try:
    from blindspot import BlindSpotDetection  # noqa: F401
except Exception:
    pass

try:
    import homography  # noqa: F401
except Exception:
    pass

try:
    from collsion_alert import CollisionAlert  # noqa: F401
except Exception:
    pass

# Protobuf schema
try:
    import proto_messages.schemas.proto.data_pb2 as _data
except Exception as _e:
    _data = None

# ----------------- COCO class-name mapping (Ultralytics default) --------------
COCO_NAMES: Dict[int, str] = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane", 5: "bus", 6: "train", 7: "truck",
    8: "boat", 9: "traffic light", 10: "fire hydrant", 11: "stop sign", 12: "parking meter", 13: "bench",
    14: "bird", 15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow", 20: "elephant", 21: "bear", 22: "zebra",
    23: "giraffe", 24: "backpack", 25: "umbrella", 26: "handbag", 27: "tie", 28: "suitcase", 29: "frisbee",
    30: "skis", 31: "snowboard", 32: "sports ball", 33: "kite", 34: "baseball bat", 35: "baseball glove",
    36: "skateboard", 37: "surfboard", 38: "tennis racket", 39: "bottle", 40: "wine glass", 41: "cup",
    42: "fork", 43: "knife", 44: "spoon", 45: "bowl", 46: "banana", 47: "apple", 48: "sandwich", 49: "orange",
    50: "broccoli", 51: "carrot", 52: "hot dog", 53: "pizza", 54: "donut", 55: "cake", 56: "chair", 57: "couch",
    58: "potted plant", 59: "bed", 60: "dining table", 61: "toilet", 62: "tv", 63: "laptop", 64: "mouse",
    65: "remote", 66: "keyboard", 67: "cell phone", 68: "microwave", 69: "oven", 70: "toaster", 71: "sink",
    72: "refrigerator", 73: "book", 74: "clock", 75: "vase", 76: "scissors", 77: "teddy bear", 78: "hair drier",
    79: "toothbrush"
}

# ----------------- small helpers -----------------
def _safe_resize(img: Optional[np.ndarray], size: Tuple[int, int]) -> Optional[np.ndarray]:
    if img is None:
        return None
    try:
        return cv.resize(img, size)
    except Exception:
        return None

def _safe_cvtcolor(img: Optional[np.ndarray], code: int) -> Optional[np.ndarray]:
    if img is None:
        return None
    try:
        return cv.cvtColor(img, code)
    except Exception:
        return None

def _valid_box(box, w, h) -> Optional[Tuple[int, int, int, int]]:
    """Clamp and validate an xyxy box; return None if invalid."""
    if box is None:
        return None
    try:
        x1, y1, x2, y2 = map(int, box)
    except Exception:
        return None
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(0, min(w - 1, x2))
    y2 = max(0, min(h - 1, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2

def _maybe_decode_jpeg(buf: np.ndarray) -> Optional[np.ndarray]:
    """Try to decode bytes as JPEG/PNG."""
    try:
        arr = np.frombuffer(buf, dtype=np.uint8) if isinstance(buf, (bytes, bytearray)) else buf
        img = cv.imdecode(arr, cv.IMREAD_COLOR)
        return img
    except Exception:
        return None


# =================================================
#                      ADASAlerts
# =================================================
class ADASAlerts:
    def __init__(self,
                 img_w: int, img_h: int,
                 ref_size: Dict[str, float],
                 ref_size_ids: Optional[Dict[int, float]] = None,
                 motion_mode: str = "away",
                 min_pts: int = 8,
                 prop_thr: float = 0.5,
                 redetect_every: int = 15,
                 flow_min_pix: float = 6.0,
                 klt_scale: float = 0.5,
                 klt_every: int = 2,
                 max_corners_per_side: int = 80,
                 fc_height_frac: float = 0.60,
                 fc_center_frac: float = 1.0/3.0,
                 fc_center_third_only: bool = True,
                 min_conf: float = 0.10,
                 class_names: Optional[dict] = None,
                 debug: bool = True,
                 debug_verbose: bool = False,
                 # NEW: clearly separate camera topics (adjust to match your publishers)
                 front_img_topic: str = "image_front",
                 back_img_topic: str = "camera1",
                 # If your UYVY frames are not 1080x1920, adjust here
                 uyvy_w: int = 1920,
                 uyvy_h: int = 1080):

        self.img_w = int(img_w)
        self.img_h = int(img_h)
        self.ref_size = ref_size if isinstance(ref_size, dict) else {}
        self.ref_size_ids = ref_size_ids or {}  # area thresholds by class id
        self.debug = bool(debug)
        self.debug_verbose = bool(debug_verbose)
        self.min_conf = float(min_conf)
        self.class_names = class_names or COCO_NAMES

        # Blind-zone boundaries (image thirds, full-res domain)
        self.blind_margin = self.img_w // 3

        # KLT params / state
        self.motion_mode = motion_mode if motion_mode in ("away", "toward") else "away"
        self.min_pts = max(1, int(min_pts))
        self.prop_thr = float(prop_thr)
        self.redetect_every = max(1, int(redetect_every))
        self.flow_min_pix = float(flow_min_pix)

        self.klt_scale = float(klt_scale)
        self.klt_every = max(1, int(klt_every))
        self.max_corners_per_side = int(max_corners_per_side)

        self.feature_params = dict(maxCorners=300, qualityLevel=0.2, minDistance=7, blockSize=7)
        self.lk_params = dict(winSize=(13, 13), maxLevel=1,
                              criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 10, 0.05))

        # KLT state (scaled domain)
        self.old_gray: Optional[np.ndarray] = None
        self.p0: Optional[np.ndarray] = None
        self.last_redetect = 0
        self._last_bs = set()

        # Forward collision params
        self.fc_height_frac = float(fc_height_frac)
        self.fc_center_frac = float(fc_center_frac)
        self.fc_center_third_only = bool(fc_center_third_only)

        # Runtime state
        self.images: Dict[str, Optional[np.ndarray]] = {'front': None, 'back': None}
        self.detections: Dict[str, list] = {'front': [], 'back': []}
        self.frame_count = 0

        # Expected UYVY dimensions (used to detect raw buffers)
        self._uyvy_w = int(uyvy_w)
        self._uyvy_h = int(uyvy_h)
        self._uyvy_bytes = self._uyvy_w * self._uyvy_h * 2

        # eCAL init (single place)
        if ecal_core is not None:
            try:
                ecal_core.initialize(sys.argv, 'adas_alert_node')
            except Exception:
                # If already initted elsewhere, ignore
                pass

        # Topics (configure your publishers to match these)
        self.front_img_topic = front_img_topic
        self.back_img_topic = back_img_topic
        det_topics = {"front": "front_object_detection",
                      "back":  "back_object_detection"}

        # Subscribers
        if ProtoSubscriber is not None and _data is not None:
            try:
                # detection subscribers
                for cam in ['front', 'back']:
                    sub_det = ProtoSubscriber(det_topics[cam], _data.Data)
                    sub_det.set_callback(self._mk_det_cb(cam))

                # image subscribers
                sub_img_front = ProtoSubscriber(self.front_img_topic, _data.Data)
                sub_img_front.set_callback(self._mk_img_cb('front'))

                sub_img_back = ProtoSubscriber(self.back_img_topic, _data.Data)
                sub_img_back.set_callback(self._mk_img_cb('back'))
            except Exception as e:
                if self.debug:
                    print(f"[WARN] eCAL subscriber setup failed: {e}")
        else:
            if self.debug:
                print("[WARN] eCAL not available – running in offline mode (no subscribers).")

        if self.debug:
            self._print_thresholds()

        # GUI flags
        self._gui_ready = False

    # ---------- Detection parsing (supports your segmentation_results) ----------
    def _mk_det_cb(self, cam: str):
        """
        Accepts either:
          • A list of dicts like: {"confidence": float, "class": int, "xyxy": [x1,y1,x2,y2]}
          • Ultralytics Result-like objects with .boxes.xyxy and .boxes.cls
        Converts to internal: {'label': str, 'box': (x1,y1,x2,y2), 'conf': float, 'cls': int}
        """
        def cb(_, msg, ts):
            try:
                raw = pickle.loads(msg.data)
            except Exception:
                if self.debug:
                    print(f"[WARN] det cb {cam}: pickle load failed")
                return

            dets = []
            try:
                items: Iterable[Any] = raw if isinstance(raw, (list, tuple)) else [raw]
                for r in items:
                    # Case A: dict-style
                    if isinstance(r, dict) and 'xyxy' in r and ('class' in r or 'label' in r):
                        xyxy = r.get('xyxy')
                        cls  = r.get('class', None)
                        conf = r.get('confidence', None)
                        label = r.get('label', None)
                        if label is None and cls is not None:
                            try:
                                label = self.class_names.get(int(cls), str(int(cls)))
                            except Exception:
                                label = str(cls) if cls is not None else None
                        if xyxy is not None and label is not None:
                            if conf is None or conf >= self.min_conf:
                                dets.append({'label': str(label),
                                             'box': tuple(map(float, xyxy)),
                                             'conf': float(conf) if conf is not None else None,
                                             'cls': int(cls) if cls is not None else None})
                        continue

                    # Case B: Ultralytics Result-like
                    boxes = getattr(r, "boxes", None)
                    names = getattr(r, "names", {}) if hasattr(r, "names") and isinstance(r.names, dict) else self.class_names
                    if boxes is None:
                        continue
                    coords = getattr(boxes, "xyxy", None)
                    classes = getattr(boxes, "cls", None)
                    confs = getattr(boxes, "conf", None)

                    if coords is None or classes is None:
                        continue

                    xyxy = coords.cpu().numpy() if hasattr(coords, "cpu") else np.array(coords)
                    cls_arr = classes.cpu().numpy().astype(int) if hasattr(classes, "cpu") else np.array(classes, dtype=int)
                    conf_arr = None
                    if confs is not None:
                        conf_arr = confs.cpu().numpy() if hasattr(confs, "cpu") else np.array(confs)

                    n = min(len(xyxy), len(cls_arr))
                    for i in range(n):
                        cf = float(conf_arr[i]) if conf_arr is not None and i < len(conf_arr) else None
                        if cf is not None and cf < self.min_conf:
                            continue
                        b = tuple(map(float, xyxy[i]))
                        c = int(cls_arr[i])
                        lab = names.get(c, str(c)) if isinstance(names, dict) else str(c)
                        dets.append({'label': lab, 'box': b, 'conf': cf, 'cls': c})

                self.detections[cam] = dets
            except Exception as e:
                if self.debug:
                    print(f"[WARN] Det callback {cam} parse failed: {e}")
        return cb

    # ---------- Image callbacks ----------
    def _mk_img_cb(self, cam: str):
        def cb(_, msg, ts):
            try:
                raw = pickle.loads(msg.data)
            except Exception:
                if self.debug:
                    print(f"[WARN] img cb {cam}: pickle load failed")
                return

            img = None
            try:
                # Case 1: raw bytes (UYVY or compressed)
                if isinstance(raw, (bytes, bytearray)):
                    buf = np.frombuffer(raw, dtype=np.uint8)
                    # Try UYVY (exact size match)
                    if buf.size == self._uyvy_bytes:
                        try:
                            frame = buf.reshape((self._uyvy_h, self._uyvy_w, 2))
                            img = _safe_cvtcolor(frame, cv.COLOR_YUV2BGR_UYVY)
                        except Exception:
                            img = None
                    # Try decode as JPEG/PNG if not UYVY
                    if img is None:
                        img = _maybe_decode_jpeg(buf)

                # Case 2: numpy array (BGR or RGB)
                elif isinstance(raw, np.ndarray):
                    if raw.ndim == 3 and raw.shape[2] in (3, 4):
                        # Heuristic: try RGB->BGR first; if conversion fails, keep as BGR
                        try:
                            img = _safe_cvtcolor(raw[:, :, :3], cv.COLOR_RGB2BGR)
                            if img is None:
                                img = raw.copy()
                        except Exception:
                            img = raw.copy()
                    elif raw.ndim == 2:
                        # Single-channel – treat as already grayscale and convert to BGR for consistency
                        img = cv.cvtColor(raw, cv.COLOR_GRAY2BGR)

                # Final guard
                if img is None:
                    if self.debug:
                        t = type(raw).__name__
                        shape = getattr(raw, "shape", None)
                        print(f"[WARN] img cb {cam}: unsupported payload ({t}, shape={shape})")
                    return

                img = _safe_resize(img, (self.img_w, self.img_h))
            except Exception as e:
                if self.debug:
                    print(f"[ERROR] Image conversion {cam}: {e}")
                img = None

            if img is not None:
                self.images[cam] = img
                if cam == 'back' and self.old_gray is None:
                    self.old_gray = self._back_gray_scaled()
                    self._detect_new_points(force=True)
        return cb

    # ---------- Debug ----------
    def _print_thresholds(self):
        print("\n[ADAS DEBUG] Thresholds / Params")
        print(f" image_size: {self.img_w}x{self.img_h}")
        print(f" blind_margin (third): {self.blind_margin}")
        print(f" motion_mode: {self.motion_mode}  (dot {'<' if self.motion_mode=='away' else '>'} 0)")
        print(f" KLT min_pts/side/frame: {self.min_pts}  prop_thr/frame: {self.prop_thr}")
        print(f" redetect_every: {self.redetect_every}  flow_min_pix: {self.flow_min_pix}")
        print(f" KLT budget: scale={self.klt_scale} every={self.klt_every} max_corners/side={self.max_corners_per_side}")
        print(f" KLT feature_params: {self.feature_params}")
        print(f" KLT lk_params: {self.lk_params}")
        print(f" FC height instant trigger frac: {self.fc_height_frac:.3f}")
        print(f" FC center band frac (soft area gate): {self.fc_center_frac:.3f}")
        print(f" FC center_third_only: {self.fc_center_third_only}")
        print(f" min_conf: {self.min_conf}")
        print(f" topics: front='{self.front_img_topic}', back='{self.back_img_topic}'")
        print(f" UYVY expected: {self._uyvy_w}x{self._uyvy_h} bytes={self._uyvy_bytes}\n")

    def _back_gray_scaled(self) -> Optional[np.ndarray]:
        if self.images['back'] is None:
            return None
        g = _safe_cvtcolor(self.images['back'], cv.COLOR_BGR2GRAY)
        if g is None:
            return None
        if self.klt_scale != 1.0:
            sw = max(2, int(self.img_w * self.klt_scale))
            sh = max(2, int(self.img_h * self.klt_scale))
            g = _safe_resize(g, (sw, sh))
        return g

    def _detect_new_points(self, force=False):
        if self.images['back'] is None:
            return
        gray = self._back_gray_scaled()
        if gray is None:
            return

        need = (self.p0 is None) or force or \
               (self.frame_count - self.last_redetect >= self.redetect_every) or \
               (len(self.p0) < self.min_pts * 2)
        if not need:
            return

        h, w = gray.shape[:2]
        left_xmax = int((self.img_w // 3) * self.klt_scale)
        right_xmin = int((self.img_w - self.img_w // 3) * self.klt_scale)

        mask_left = np.zeros_like(gray, dtype=np.uint8);  mask_left[:,   :left_xmax] = 255
        mask_right= np.zeros_like(gray, dtype=np.uint8);  mask_right[:, right_xmin:] = 255

        pts_left = cv.goodFeaturesToTrack(gray, mask=mask_left, **self.feature_params)
        pts_right= cv.goodFeaturesToTrack(gray, mask=mask_right, **self.feature_params)

        def cap_side(pts):
            if pts is None:
                return None
            if len(pts) > self.max_corners_per_side:
                idx = np.random.choice(len(pts), self.max_corners_per_side, replace=False)
                pts = pts[idx]
            return pts.astype(np.float32)

        pl = cap_side(pts_left)
        pr = cap_side(pts_right)

        if pl is None and pr is None:
            self.p0 = None
        elif pl is None:
            self.p0 = pr
        elif pr is None:
            self.p0 = pl
        else:
            self.p0 = np.vstack([pl, pr])

        self.old_gray = gray
        self.last_redetect = self.frame_count

    # ---------- Blind-spot (downscaled + skipped) ----------
    def _blindspot_sides(self):
        if self.images['back'] is None:
            return set()
        if (self.frame_count % self.klt_every) != 0:
            return self._last_bs

        gray = self._back_gray_scaled()
        if gray is None:
            return set()

        if self.old_gray is None or self.p0 is None or self.p0.size == 0:
            self.old_gray = gray
            self._detect_new_points(force=True)
            self._last_bs = set()
            return self._last_bs

        try:
            p1, st, err = cv.calcOpticalFlowPyrLK(self.old_gray, gray, self.p0, None, **self.lk_params)
        except Exception:
            p1, st = None, None

        if p1 is None or st is None:
            self.old_gray = gray
            self._detect_new_points(force=True)
            self._last_bs = set()
            return self._last_bs

        good_mask = (st.reshape(-1) == 1)
        if good_mask.sum() == 0:
            self.old_gray = gray
            self._detect_new_points(force=True)
            self._last_bs = set()
            return self._last_bs

        good_new = p1.reshape(-1, 2)[good_mask]
        good_old = self.p0.reshape(-1, 2)[good_mask]

        w_s = int(self.img_w * self.klt_scale)
        h_s = int(self.img_h * self.klt_scale)
        cx, cy = w_s * 0.5, h_s * 0.5
        blind_margin_s = int((self.img_w // 3) * self.klt_scale)

        left_cnt = right_cnt = left_match = right_match = 0
        eff_thr = max(0.0, self.flow_min_pix * self.klt_scale)

        for n, o in zip(good_new, good_old):
            ox, oy = float(o[0]), float(o[1])
            nx, ny = float(n[0]), float(n[1])

            if ox <= blind_margin_s:
                side = 'left'
            elif ox >= (w_s - blind_margin_s):
                side = 'right'
            else:
                continue

            mvx, mvy = (nx - ox), (ny - oy)
            if float(np.hypot(mvx, mvy)) < eff_thr:
                continue

            cvectx, cvecty = (cx - ox), (cy - oy)
            dot = float(mvx * cvectx + mvy * cvecty)
            cond = (dot < 0) if (self.motion_mode == "away") else (dot > 0)

            if side == 'left':
                left_cnt += 1
                if cond: left_match += 1
            else:
                right_cnt += 1
                if cond: right_match += 1

        sides = set()
        if left_cnt >= self.min_pts and (left_match / max(1, left_cnt)) >= self.prop_thr:
            sides.add('blind_left')
        if right_cnt >= self.min_pts and (right_match / max(1, right_cnt)) >= self.prop_thr:
            sides.add('blind_right')

        if self.debug_verbose:
            try:
                lprop = left_match / max(1, left_cnt)
                rprop = right_match / max(1, right_cnt)
                print(f"[KLT#{self.frame_count}] L {left_match}/{left_cnt} ({lprop:.2f}) "
                      f"R {right_match}/{right_cnt} ({rprop:.2f})  scale={self.klt_scale} skip={self.klt_every}")
            except Exception:
                pass

        self.old_gray = gray
        self.p0 = good_new.reshape(-1, 1, 2) if good_new.size else None
        self._detect_new_points()
        self._last_bs = sides
        return sides

    # ---------- Helpers for FC/BC threshold lookup ----------
    def _need_area_ratio(self, label: Optional[str], cls: Optional[int]) -> float:
        # Priority: label in ref_size -> cls id in ref_size_ids -> generic default
        if label is not None and label in self.ref_size:
            return float(self.ref_size[label])
        if cls is not None and cls in self.ref_size_ids:
            return float(self.ref_size_ids[cls])
        # Default small-ish requirement for center-band area
        return 0.03  # ~3% of frame

    # ---------- Forward collision ----------
    def _forward_collision_now(self):
        dets = self.detections.get('front') or []
        if not dets or self.images.get('front') is None:
            return False

        w, h = self.img_w, self.img_h
        cx_min_third = w / 3.0
        cx_max_third = 2.0 * w / 3.0

        half = 0.5 * self.fc_center_frac * w
        cx_min_soft, cx_max_soft = (w * 0.5 - half), (w * 0.5 + half)

        for det in dets:
            label = det.get('label')
            box   = det.get('box')
            cls   = det.get('cls')
            if box is None:
                continue

            vb = _valid_box(box, w, h)
            if vb is None:
                continue

            x1, y1, x2, y2 = vb
            cx_box = 0.5 * (x1 + x2)

            # Require middle third for ANY forward-collision consideration
            if self.fc_center_third_only and not (cx_min_third <= cx_box <= cx_max_third):
                continue

            # Height override (strong immediate trigger)
            h_ratio = (y2 - y1) / float(max(1, h))
            if h_ratio >= self.fc_height_frac:
                if self.debug_verbose:
                    print(f"[FC] HEIGHT OVERRIDE: {label}/{cls} h_ratio={h_ratio:.3f}")
                return True

            # Optional area gate (within soft center band)
            if (cx_min_soft <= cx_box <= cx_max_soft):
                area = max(0, (x2 - x1)) * max(0, (y2 - y1))
                ratio = area / float(max(1, w * h))
                need = self._need_area_ratio(label, cls)
                if ratio >= need:
                    if self.debug_verbose:
                        print(f"[FC] AREA GATE: {label}/{cls} area_ratio={ratio:.4f} need={need:.4f}")
                    return True

        return False

    # ---------- Back collision ----------
    def _back_collision_gate(self):
        dets = self.detections.get('back') or []
        if not dets or self.images.get('back') is None:
            return False
        w, h = self.img_w, self.img_h

        for det in dets:
            label = det.get('label')
            box = det.get('box')
            cls = det.get('cls')
            if box is None:
                continue
            vb = _valid_box(box, w, h)
            if vb is None:
                continue
            x1, y1, x2, y2 = vb
            cx_box = (x1 + x2) / 2

            # Only central lane for back-collision (ignore blind zones)
            if cx_box <= self.blind_margin or cx_box >= self.img_w - self.blind_margin:
                continue

            area = max(0, (x2 - x1)) * max(0, (y2 - y1))
            ratio = area / float(max(1, w * h))
            need = self._need_area_ratio(label, cls)
            if ratio >= need:
                return True
        return False

    # ---------- Drawing / UI ----------
    def _ensure_gui(self):
        if self._gui_ready:
            return
        try:
            cv.namedWindow('Front View', cv.WINDOW_NORMAL)
            cv.namedWindow('Back View', cv.WINDOW_NORMAL)
            cv.namedWindow('ADAS Alert', cv.WINDOW_NORMAL)
            cv.resizeWindow('ADAS Alert', 1080, 720)
            self._gui_ready = True
        except Exception as e:
            self._gui_ready = False
            if self.debug:
                print(f"[WARN] GUI init failed: {e}")

    def _draw_and_show(self, bs, fc, bc):
        self._ensure_gui()
        w, h = self.img_w, self.img_h

        vf = self.images.get('front')
        if vf is not None:
            try:
                dispf = vf.copy()
                for d in (self.detections.get('front') or []):
                    vb = _valid_box(d.get('box'), w, h)
                    if vb is None:
                        continue
                    x1, y1, x2, y2 = vb
                    cv.rectangle(dispf, (x1, y1), (x2, y2), (0, 255, 0), 2)
                if self._gui_ready:
                    cv.imshow('Front View', dispf)
            except Exception:
                pass

        vbk = self.images.get('back')
        if vbk is not None:
            try:
                disp = vbk.copy()
                hh, ww = disp.shape[:2]
                cv.line(disp, (self.blind_margin, 0), (self.blind_margin, hh), (0, 255, 0), 2)
                cv.line(disp, (ww - self.blind_margin, 0), (ww - self.blind_margin, hh), (0, 255, 0), 2)
                if self.p0 is not None and self.p0.size:
                    scale_up = 1.0 / max(1e-6, self.klt_scale)
                    for p in self.p0.reshape(-1, 2):
                        x_s, y_s = float(p[0]), float(p[1])
                        x = int(x_s * scale_up)
                        y = int(y_s * scale_up)
                        if 0 <= x < ww and 0 <= y < hh:
                            cv.circle(disp, (x, y), 2, (255, 0, 0), -1)
                if self._gui_ready:
                    cv.imshow('Back View', disp)
            except Exception:
                pass

        # Alert text (fixed left/right wording)
        text = ''
        if bc:
            text = 'REAR COLLISION'
        elif bs:
            if 'blind_left' in bs and 'blind_right' in bs:
                text = 'BLIND SPOT BOTH'
            elif 'blind_left' in bs:
                text = 'BLIND SPOT LEFT'
            elif 'blind_right' in bs:
                text = 'BLIND SPOT RIGHT'
        elif fc:
            text = 'FORWARD COLLISION'

        try:
            canvas = np.ones((720, 1080, 3), np.uint8) * 255
            if text:
                sz = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, 3, 3)[0]
                x = (1080 - sz[0]) // 2
                y = (720 + sz[1]) // 2
                cv.putText(canvas, text, (x, y), cv.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 255), 3)
            if self._gui_ready:
                cv.imshow('ADAS Alert', canvas)
        except Exception:
            pass

    # ---------- Main loop ----------
    def run(self):
        try:
            while True:
                self.frame_count += 1
                bs = self._blindspot_sides()
                fc = self._forward_collision_now()
                bc = self._back_collision_gate()
                self._draw_and_show(bs, fc, bc)
                try:
                    if cv.waitKey(1) & 0xFF == 27:
                        break
                except Exception:
                    pass
                time.sleep(0.02)
        except KeyboardInterrupt:
            pass
        except Exception as e:
            if self.debug:
                print(f"[ERROR] run loop: {e}")
        finally:
            try:
                cv.destroyAllWindows()
            except Exception:
                pass
            if ecal_core is not None:
                try:
                    ecal_core.finalize()
                except Exception:
                    pass


if __name__ == '__main__':
    # Area thresholds tuned for 480x270 (ratio of bbox area to frame area)
    ref_size_by_label = {
        'person': 0.025, 'bicycle': 0.020, 'car': 0.035, 'motorcycle': 0.025, 'bus': 0.050, 'truck': 0.050,
        'train': 0.050, 'traffic light': 0.010, 'stop sign': 0.010, 'bench': 0.015,
        'dog': 0.015, 'cat': 0.015, 'horse': 0.030, 'sheep': 0.030, 'cow': 0.030,
        'elephant': 0.060, 'bear': 0.060, 'zebra': 0.040, 'giraffe': 0.060
    }
    # Same thresholds but by class id (fallback if label mismatch)
    ref_size_by_id = {cid: ref_size_by_label.get(name, 0.03) for cid, name in COCO_NAMES.items()}

    # NOTE: Set these to your actual UYVY buffer size if not 1920x1080
    CAM_W = 1920 // 4
    CAM_H = 1080 // 4
    UYVY_W = 1920
    UYVY_H = 1080

    node = ADASAlerts(
        img_w=CAM_W, img_h=CAM_H,
        ref_size=ref_size_by_label,
        ref_size_ids=ref_size_by_id,
        motion_mode="away",
        min_pts=8, prop_thr=0.80,
        redetect_every=15,
        flow_min_pix=6.0,
        fc_height_frac=0.60,        # lowered
        fc_center_frac=1.0/3.0,     # wider soft band
        fc_center_third_only=True,  # keep gating by middle third
        min_conf=0.10,
        class_names=COCO_NAMES,
        klt_scale=0.5,
        klt_every=2,
        max_corners_per_side=80,
        debug=True, debug_verbose=False,
        front_img_topic="camera_front",  # <-- make sure your front publisher uses this
        back_img_topic="camera_back",    # <-- and your back publisher uses this
        uyvy_w=UYVY_W, uyvy_h=UYVY_H
    )
    node.run()
