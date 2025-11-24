import sys
import time
import pickle
import argparse
import pathlib as Path
import os
from collections import deque, defaultdict
from typing import Optional, Tuple, Dict, Any
from enum import IntEnum

# --- FIX: ADD PATH BEFORE IMPORTING CUSTOM MODULES ---
# This enables Python to find 'proto_messages' in the parent folder
sys.path.append(str(Path.Path(__file__).absolute().parent.parent)+"/")

# Graphics and Math
import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt

# eCAL
import ecal.core.core as ecal_core
from ecal.core.publisher import ProtoPublisher
from ecal.core.subscriber import ProtoSubscriber

# Custom Project Imports
try:
    import proto_messages.schemas.proto.data_pb2 as _data 
except ImportError:
    print("[CRITICAL ERROR] Could not import 'proto_messages'. Check your folder structure.")
    print(f"Current Path searched: {sys.path}")
    sys.exit(1)

# CAN Bus
try:
    import can
except ImportError:
    print("[ERROR] 'can' library not found. Please run: pip install python-can")
    # We continue without exiting so you can at least see the video if CAN fails
    pass 

ecal_core.initialize("blindspot_publisher")

# =================================================
#               CAN BUS CONFIGURATION
# =================================================

class AlertType(IntEnum):
    ALERT_NONE        = 0
    ALERT_LEFT_BS     = 1
    ALERT_RIGHT_BS    = 2
    ALERT_DUAL_BS     = 3
    ALERT_FORWARD_COL = 4
    ALERT_REAR_COL    = 5

ALERT_RX_ID  = 0x200  # Jetson -> ESP32 (alerts)

class AlertCanSender:
    def __init__(self, channel: str = "can0", bitrate: int = 500000):
        self.channel = channel
        self.bitrate = bitrate
        self.bus = None
        try:
            # python-can with SocketCAN
            self.bus = can.interface.Bus(channel=self.channel, bustype="socketcan", bitrate=bitrate)
            print(f"[CAN] Successfully connected to {channel}")
        except Exception as e:
            print(f"[CAN] WARNING: Could not connect to {channel}. Alerts will NOT be sent.")
            # print(f"[CAN] Error details: {e}")

    def send_alert(self, alert: AlertType):
        """Send alert frame to ESP32 (Fire and Forget)."""
        if self.bus is None:
            return

        data = [int(alert), 0, 0, 0, 0, 0, 0, 0]
        msg = can.Message(
            arbitration_id=ALERT_RX_ID,
            is_extended_id=False,
            data=data
        )
        try:
            self.bus.send(msg)
        except can.CanError as e:
            print(f"[CAN ERR] Failed to send: {e}")

# =================================================
#           COCO & HELPER FUNCTIONS
# =================================================

COCO_NAMES = {
    0:"person",1:"bicycle",2:"car",3:"motorcycle",4:"airplane",5:"bus",6:"train",7:"truck",
    8:"boat",9:"traffic light",10:"fire hydrant",11:"stop sign",12:"parking meter",13:"bench",
    14:"bird",15:"cat",16:"dog",17:"horse",18:"sheep",19:"cow",20:"elephant",21:"bear",22:"zebra",
    23:"giraffe",24:"backpack",25:"umbrella",26:"handbag",27:"tie",28:"suitcase",29:"frisbee",
    30:"skis",31:"snowboard",32:"sports ball",33:"kite",34:"baseball bat",35:"baseball glove",
    36:"skateboard",37:"surfboard",38:"tennis racket",39:"bottle",40:"wine glass",41:"cup",
    42:"fork",43:"knife",44:"spoon",45:"bowl",46:"banana",47:"apple",48:"sandwich",49:"orange",
    50:"broccoli",51:"carrot",52:"hot dog",53:"pizza",54:"donut",55:"cake",56:"chair",57:"couch",
    58:"potted plant",59:"bed",60:"dining table",61:"toilet",62:"tv",63:"laptop",64:"mouse",
    65:"remote",66:"keyboard",67:"cell phone",68:"microwave",69:"oven",70:"toaster",71:"sink",
    72:"refrigerator",73:"book",74:"clock",75:"vase",76:"scissors",77:"teddy bear",78:"hair drier",
    79:"toothbrush"
}

def _safe_resize(img: Optional[np.ndarray], size: Tuple[int, int]) -> Optional[np.ndarray]:
    if img is None: return None
    try: return cv.resize(img, size)
    except Exception: return None

def _safe_cvtcolor(img: Optional[np.ndarray], code: int) -> Optional[np.ndarray]:
    if img is None: return None
    try: return cv.cvtColor(img, code)
    except Exception: return None

def _valid_box(box, w, h) -> Optional[Tuple[int, int, int, int]]:
    if box is None: return None
    try: x1, y1, x2, y2 = map(int, box)
    except Exception: return None
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(0, min(w - 1, x2))
    y2 = max(0, min(h - 1, y2))
    if x2 <= x1 or y2 <= y1: return None
    return x1, y1, x2, y2

# =================================================
#                  ADASAlerts
# =================================================

class ADASAlerts:
    def __init__(self, img_w, img_h,
                 ref_size: Dict[str, float],
                 ref_size_ids: Optional[Dict[int, float]] = None,
                 motion_mode="away",
                 min_pts=8,
                 prop_thr=0.5,
                 redetect_every=15,
                 flow_min_pix=6.0,
                 klt_scale=0.5,
                 klt_every=2,
                 max_corners_per_side=80,
                 fc_height_frac=0.60,
                 fc_center_frac=1.0/3.0,
                 fc_center_third_only=True,
                 min_conf: float = 0.10,
                 class_names: Optional[dict] = None,
                 debug=True,
                 debug_verbose=False):

        self.img_w = int(img_w)
        self.img_h = int(img_h)
        self.ref_size = ref_size if isinstance(ref_size, dict) else {}
        self.ref_size_ids = ref_size_ids or {}
        self.debug = bool(debug)
        self.debug_verbose = bool(debug_verbose)
        self.min_conf = float(min_conf)

        # Class mapping
        self.class_names = class_names or COCO_NAMES

        # Blind-zone boundaries
        self.blind_margin = self.img_w // 3

        # KLT params
        self.motion_mode = motion_mode if motion_mode in ("away", "toward") else "away"
        self.min_pts = max(1, int(min_pts))
        self.prop_thr = float(prop_thr)
        self.redetect_every = max(1, int(redetect_every))
        self.flow_min_pix = float(flow_min_pix)

        # Budget knobs
        self.klt_scale = float(klt_scale)
        self.klt_every = max(1, int(klt_every))
        self.max_corners_per_side = int(max_corners_per_side)

        self.feature_params = dict(maxCorners=300, qualityLevel=0.2, minDistance=7, blockSize=7)
        self.lk_params = dict(winSize=(13, 13), maxLevel=1,
                              criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 10, 0.05))

        # KLT state
        self.old_gray: Optional[np.ndarray] = None
        self.p0: Optional[np.ndarray] = None
        self.last_redetect = 0
        self._last_bs = set()

        # Forward collision params
        self.fc_height_frac = float(fc_height_frac)
        self.fc_center_frac = float(fc_center_frac)
        self.fc_center_third_only = bool(fc_center_third_only)

        # Runtime state
        self.images = {'front': None, 'back': None}
        self.detections = {'front': [], 'back': []}
        self.frame_count = 0
        self._gui_ready = False

        # --- INIT CAN SENDER & STATE ---
        self.can_sender = AlertCanSender(channel="can0")
        self.last_can_alert = AlertType.ALERT_NONE
        self.last_can_time = 0

        # eCAL init
        try:
            ecal_core.initialize('adas_alert_node')
        except Exception:
            pass

        # Topics
        front_img_topic = "image_front"
        back_img_topic  = "camera1"
        det_topics = {"front": "front_object_detection", "back":  "back_object_detection"}

        # Subscribers
        try:
            for cam in ['front', 'back']:
                sub_det = ProtoSubscriber(det_topics[cam], _data.Data)
                sub_det.set_callback(self._mk_det_cb(cam))

            sub_img_front = ProtoSubscriber(front_img_topic, _data.Data)
            sub_img_front.set_callback(self._mk_img_cb('front'))

            sub_img_back = ProtoSubscriber(back_img_topic, _data.Data)
            sub_img_back.set_callback(self._mk_img_cb('back'))
        except Exception as e:
            if self.debug: print(f"[WARN] eCAL subscriber setup failed: {e}")

        if self.debug: self._print_thresholds()

    # ---------- Detection parsing ----------
    def _mk_det_cb(self, cam):
        def cb(_, msg, ts):
            try:
                raw = pickle.loads(msg.data)
            except Exception:
                return

            dets = []
            try:
                items = raw if isinstance(raw, (list, tuple)) else [raw]
                for r in items:
                    # Case A: dict
                    if isinstance(r, dict) and 'xyxy' in r:
                        xyxy = r.get('xyxy')
                        cls  = r.get('class', None)
                        conf = r.get('confidence', None)
                        label = r.get('label', None)
                        if label is None and cls is not None:
                            label = self.class_names.get(int(cls), str(int(cls)))
                        
                        if xyxy is not None:
                             if conf is None or conf >= self.min_conf:
                                dets.append({'label': str(label), 'box': tuple(map(float, xyxy)), 
                                             'conf': float(conf) if conf else None, 'cls': int(cls) if cls is not None else None})
                        continue

                    # Case B: Ultralytics Result
                    boxes = getattr(r, "boxes", None)
                    names = getattr(r, "names", {}) if hasattr(r, "names") else self.class_names
                    if boxes is None: continue
                    coords = getattr(boxes, "xyxy", None)
                    classes = getattr(boxes, "cls", None)
                    confs = getattr(boxes, "conf", None)

                    if coords is None or classes is None: continue
                    
                    xyxy_arr = coords.cpu().numpy() if hasattr(coords, "cpu") else np.array(coords)
                    cls_arr = classes.cpu().numpy().astype(int) if hasattr(classes, "cpu") else np.array(classes, dtype=int)
                    conf_arr = confs.cpu().numpy() if confs is not None and hasattr(confs, "cpu") else (np.array(confs) if confs is not None else None)

                    n = min(len(xyxy_arr), len(cls_arr))
                    for i in range(n):
                        cf = float(conf_arr[i]) if conf_arr is not None else None
                        if cf is not None and cf < self.min_conf: continue
                        b = tuple(map(float, xyxy_arr[i]))
                        c = int(cls_arr[i])
                        lab = names.get(c, str(c))
                        dets.append({'label': lab, 'box': b, 'conf': cf, 'cls': c})
                
                self.detections[cam] = dets
            except Exception as e:
                if self.debug: print(f"[WARN] Det callback {cam} parse failed: {e}")
        return cb

    # ---------- Image callbacks ----------
    def _mk_img_cb(self, cam):
        def cb(_, msg, ts):
            try:
                raw = pickle.loads(msg.data)
            except Exception: return
            img = None
            try:
                if cam == 'back':
                    buf = np.frombuffer(raw, dtype=np.uint8)
                    expected = 1080 * 1920 * 2
                    if buf.size == expected:
                        frame = buf.reshape((1080, 1920, 2))
                        img = _safe_cvtcolor(frame, cv.COLOR_YUV2BGR_UYVY)
                else:
                    if isinstance(raw, np.ndarray) and raw.ndim == 3:
                        img = raw.copy()
                img = _safe_resize(img, (self.img_w, self.img_h))
            except Exception: img = None

            if img is not None:
                self.images[cam] = img
                if cam == 'back' and self.old_gray is None:
                    self.old_gray = self._back_gray_scaled()
                    self._detect_new_points(force=True)
        return cb

    def _print_thresholds(self):
        print(f"[ADAS DEBUG] Running with CAN support (optimized).")
        print(f" image_size: {self.img_w}x{self.img_h}")

    # ---------- Core Logic Methods ----------
    def _back_gray_scaled(self) -> Optional[np.ndarray]:
        if self.images['back'] is None: return None
        g = _safe_cvtcolor(self.images['back'], cv.COLOR_BGR2GRAY)
        if g is not None and self.klt_scale != 1.0:
            sw = max(2, int(self.img_w * self.klt_scale))
            sh = max(2, int(self.img_h * self.klt_scale))
            g = _safe_resize(g, (sw, sh))
        return g

    def _detect_new_points(self, force=False):
        if self.images['back'] is None: return
        gray = self._back_gray_scaled()
        if gray is None: return
        
        need = (self.p0 is None) or force or \
               (self.frame_count - self.last_redetect >= self.redetect_every) or \
               (len(self.p0) < self.min_pts * 2)
        if not need: return

        h, w = gray.shape[:2]
        left_xmax = int((self.img_w // 3) * self.klt_scale)
        right_xmin = int((self.img_w - self.img_w // 3) * self.klt_scale)

        mask_left = np.zeros_like(gray, dtype=np.uint8);  mask_left[:,   :left_xmax] = 255
        mask_right= np.zeros_like(gray, dtype=np.uint8);  mask_right[:, right_xmin:] = 255

        pts_left = cv.goodFeaturesToTrack(gray, mask=mask_left, **self.feature_params)
        pts_right= cv.goodFeaturesToTrack(gray, mask=mask_right, **self.feature_params)

        def cap_side(pts):
            if pts is None: return None
            if len(pts) > self.max_corners_per_side:
                idx = np.random.choice(len(pts), self.max_corners_per_side, replace=False)
                pts = pts[idx]
            return pts.astype(np.float32)

        pl, pr = cap_side(pts_left), cap_side(pts_right)
        if pl is None and pr is None: self.p0 = None
        elif pl is None: self.p0 = pr
        elif pr is None: self.p0 = pl
        else: self.p0 = np.vstack([pl, pr])

        self.old_gray = gray
        self.last_redetect = self.frame_count

    def _blindspot_sides(self):
        if self.images['back'] is None: return set()
        if (self.frame_count % self.klt_every) != 0: return self._last_bs
        gray = self._back_gray_scaled()
        if gray is None: return set()

        if self.old_gray is None or self.p0 is None or self.p0.size == 0:
            self.old_gray = gray; self._detect_new_points(force=True)
            self._last_bs = set(); return self._last_bs

        try: p1, st, err = cv.calcOpticalFlowPyrLK(self.old_gray, gray, self.p0, None, **self.lk_params)
        except Exception: p1, st = None, None

        if p1 is None or st is None or (st.reshape(-1)==1).sum() == 0:
            self.old_gray = gray; self._detect_new_points(force=True)
            self._last_bs = set(); return self._last_bs

        good_mask = (st.reshape(-1) == 1)
        good_new = p1.reshape(-1, 2)[good_mask]
        good_old = self.p0.reshape(-1, 2)[good_mask]

        w_s = int(self.img_w * self.klt_scale)
        blind_margin_s = int((self.img_w // 3) * self.klt_scale)
        cx, cy = w_s * 0.5, (self.img_h * self.klt_scale) * 0.5
        
        left_cnt, right_cnt, left_match, right_match = 0, 0, 0, 0
        eff_thr = max(0.0, self.flow_min_pix * self.klt_scale)

        for n, o in zip(good_new, good_old):
            ox, oy = float(o[0]), float(o[1])
            nx, ny = float(n[0]), float(n[1])
            
            if ox <= blind_margin_s: side = 'left'
            elif ox >= (w_s - blind_margin_s): side = 'right'
            else: continue

            mvx, mvy = (nx - ox), (ny - oy)
            if float(np.hypot(mvx, mvy)) < eff_thr: continue
            
            dot = float(mvx * (cx - ox) + mvy * (cy - oy))
            cond = (dot < 0) if (self.motion_mode == "away") else (dot > 0)

            if side == 'left':
                left_cnt += 1; 
                if cond: left_match += 1
            else:
                right_cnt += 1
                if cond: right_match += 1

        sides = set()
        if left_cnt >= self.min_pts and (left_match / max(1, left_cnt)) >= self.prop_thr: sides.add('blind_left')
        if right_cnt >= self.min_pts and (right_match / max(1, right_cnt)) >= self.prop_thr: sides.add('blind_right')

        self.old_gray = gray
        self.p0 = good_new.reshape(-1, 1, 2)
        self._detect_new_points()
        self._last_bs = sides
        return sides

    def _need_area_ratio(self, label: Optional[str], cls: Optional[int]) -> float:
        if label is not None and label in self.ref_size: return float(self.ref_size[label])
        if cls is not None and cls in self.ref_size_ids: return float(self.ref_size_ids[cls])
        return 0.03

    def _forward_collision_now(self):
        dets = self.detections.get('front') or []
        if not dets or self.images.get('front') is None: return False
        w, h = self.img_w, self.img_h
        cx_min_third, cx_max_third = w / 3.0, 2.0 * w / 3.0
        cx_min_soft, cx_max_soft = (w * 0.5 - (0.5 * self.fc_center_frac * w)), (w * 0.5 + (0.5 * self.fc_center_frac * w))

        for det in dets:
            box = det.get('box'); vb = _valid_box(box, w, h)
            if vb is None: continue
            x1, y1, x2, y2 = vb
            cx_box = 0.5 * (x1 + x2)
            
            if self.fc_center_third_only and not (cx_min_third <= cx_box <= cx_max_third): continue
            
            h_ratio = (y2 - y1) / float(max(1, h))
            if h_ratio >= self.fc_height_frac: return True
            
            if (cx_min_soft <= cx_box <= cx_max_soft):
                ratio = (max(0, x2-x1) * max(0, y2-y1)) / float(max(1, w * h))
                if ratio >= self._need_area_ratio(det.get('label'), det.get('cls')): return True
        return False

    def _back_collision_gate(self):
        dets = self.detections.get('back') or []
        if not dets or self.images.get('back') is None: return False
        w, h = self.img_w, self.img_h
        for det in dets:
            box = det.get('box'); vb = _valid_box(box, w, h)
            if vb is None: continue
            x1, y1, x2, y2 = vb
            cx_box = (x1 + x2) / 2
            if cx_box <= self.blind_margin or cx_box >= w - self.blind_margin: continue
            ratio = (max(0, x2-x1) * max(0, y2-y1)) / float(max(1, w * h))
            if ratio >= self._need_area_ratio(det.get('label'), det.get('cls')): return True
        return False

    # ---------- Drawing / UI / CAN Trigger ----------
    def _ensure_gui(self):
        if self._gui_ready: return
        try:
            cv.namedWindow('Front View', cv.WINDOW_NORMAL)
            cv.namedWindow('Back View', cv.WINDOW_NORMAL)
            cv.namedWindow('ADAS Alert', cv.WINDOW_NORMAL)
            cv.resizeWindow('ADAS Alert', 1080, 720)
            self._gui_ready = True
        except Exception: self._gui_ready = False

    def _trigger_can_alert(self, bs, fc, bc):
        """
        Calculates Priority and Sends CAN message.
        STRATEGY: "Burst Stop" - Send OFF multiple times to ensure immediate silence.
        """
        # 1. Determine the current required alert
        current_alert = AlertType.ALERT_NONE
        if fc:
            current_alert = AlertType.ALERT_FORWARD_COL
        elif bc:
            current_alert = AlertType.ALERT_REAR_COL
        elif 'blind_left' in bs and 'blind_right' in bs:
            current_alert = AlertType.ALERT_DUAL_BS
        elif 'blind_left' in bs:
            current_alert = AlertType.ALERT_LEFT_BS
        elif 'blind_right' in bs:
            current_alert = AlertType.ALERT_RIGHT_BS
        
        # 2. Check logic
        now = time.time()
        state_changed = (current_alert != self.last_can_alert)
        
        # If we are currently alerting (DANGER), only repeat rarely (every 0.5s)
        is_active_danger = (current_alert != AlertType.ALERT_NONE)
        time_elapsed = (now - self.last_can_time > 0.5)

        if state_changed:
            # === CRITICAL CHANGE: BURST OFF ===
            # If we are switching TO 'None' (Silence), send it twice to ensure it hits.
            if current_alert == AlertType.ALERT_NONE:
                self.can_sender.send_alert(current_alert) # First Send
                time.sleep(0.001)                         # Tiny 2ms gap
                self.can_sender.send_alert(current_alert) # Second Send (Redundancy)
                print(f"[CAN] -> STOP (Instant)")         # Debug verify
            else:
                # Switching TO Danger
                self.can_sender.send_alert(current_alert)
                print(f"[CAN] -> ALERT: {current_alert.name}")

            self.last_can_alert = current_alert
            self.last_can_time = now
            
        elif is_active_danger and time_elapsed:
            # Heartbeat for danger only
            self.can_sender.send_alert(current_alert)
            self.last_can_time = now

    def _draw_and_show(self, bs, fc, bc):
        # 1. Trigger CAN based on state
        self._trigger_can_alert(bs, fc, bc)

        # 2. Draw GUI
        self._ensure_gui()
        w, h = self.img_w, self.img_h
        
        # Front
        vf = self.images.get('front')
        if vf is not None:
            for d in (self.detections.get('front') or []):
                vb = _valid_box(d.get('box'), w, h)
                if vb: cv.rectangle(vf, (vb[0], vb[1]), (vb[2], vb[3]), (0, 255, 0), 2)
            if self._gui_ready: cv.imshow('Front View', vf)

        # Back
        vbk = self.images.get('back')
        if vbk is not None:
            disp = vbk.copy()
            cv.line(disp, (self.blind_margin, 0), (self.blind_margin, h), (0, 255, 0), 2)
            cv.line(disp, (w - self.blind_margin, 0), (w - self.blind_margin, h), (0, 255, 0), 2)
            if self.p0 is not None:
                scale_up = 1.0 / max(1e-6, self.klt_scale)
                for p in self.p0.reshape(-1, 2):
                    x, y = int(p[0] * scale_up), int(p[1] * scale_up)
                    cv.circle(disp, (x, y), 2, (255, 0, 0), -1)
            if self._gui_ready: cv.imshow('Back View', disp)

        # Alert Screen
        text = ''
        if bc: text = 'REAR COLLISION'
        elif bs:
            if 'blind_left' in bs and 'blind_right' in bs: text = 'BLIND SPOT BOTH'
            elif 'blind_left' in bs: text = 'BLIND SPOT RIGHT'
            elif 'blind_right' in bs: text = 'BLIND SPOT LEFT'
        elif fc: text = 'FORWARD COLLISION'

        canvas = np.ones((720, 1080, 3), np.uint8) * 255
        if text:
            sz = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, 3, 3)[0]
            x = (1080 - sz[0]) // 2
            y = (720 + sz[1]) // 2
            cv.putText(canvas, text, (x, y), cv.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 255), 3)
        
        if self._gui_ready: cv.imshow('ADAS Alert', canvas)

    def run(self):
        try:
            while True:
                self.frame_count += 1
                bs = self._blindspot_sides()
                fc = self._forward_collision_now()
                bc = self._back_collision_gate()
                
                # Draw and Send CAN
                self._draw_and_show(bs, fc, bc)
                
                if cv.waitKey(1) & 0xFF == 27: break
                time.sleep(0.02)
        except KeyboardInterrupt: pass
        except Exception as e:
            if self.debug: print(f"[ERROR] run loop: {e}")
        finally:
            cv.destroyAllWindows()
            try: ecal_core.finalize()
            except: pass


if __name__ == '__main__':
    ref_size_by_label = {
        'person': 0.025, 'bicycle': 0.020, 'car': 0.035, 'motorcycle': 0.025,
        'bus': 0.050, 'truck': 0.050, 'train': 0.050, 'traffic light': 0.010,
        'stop sign': 0.010, 'bench': 0.015, 'dog': 0.015, 'cat': 0.015,
        'horse': 0.030, 'sheep': 0.030, 'cow': 0.030, 'elephant': 0.060,
        'bear': 0.060, 'zebra': 0.040, 'giraffe': 0.060
    }
    ref_size_by_id = {cid: ref_size_by_label.get(name, 0.03) for cid, name in COCO_NAMES.items()}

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
        min_conf=0.10,
        class_names=COCO_NAMES,
        klt_scale=0.5,
        klt_every=2,
        max_corners_per_side=80,
        debug=True, debug_verbose=False
    )
    node.run()
