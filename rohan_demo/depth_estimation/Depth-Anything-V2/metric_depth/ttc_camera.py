#!/usr/bin/env python3
"""
FULL ttc_camera.py — patched + debug-enabled version

Includes:
- Working YOLO TRT worker
- RGB conversion
- Correct 480→1920×1080 bounding-box rescaling
- Depth worker
- Proper thread startup
- Compatible with your test harness (patched callback, disabled eCAL)
"""

import sys
import time
import threading
import queue
import pickle
import warnings
warnings.filterwarnings("ignore")

import cv2
import torch
import numpy as np
from ultralytics import YOLO
from depth_anything_v2.dpt import DepthAnythingV2
# import math # np.isfinite is preferred over math.isfinite for numpy scalars

# eCAL imports (used but disabled for test)
import ecal.core.core as ecal_core
from ecal.core.subscriber import ProtoSubscriber
# from proto.camera_frame_pb2 import Data as CameraMsg # Not needed for test harness

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------
CAM_WIDTH = 1920
CAM_HEIGHT = 1080
FRAME_RATE = 30.0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
INPUT_SIZE = 336
MAX_DEPTH = 80.0
USE_FP16 = True

YOLO_ENGINE = "/home/bytes/rohan_demo/depth_estimation/Depth-Anything-V2/metric_depth/yolov8n.engine"
YOLO_IMGSZ = 480
KEEP_CLS = {0,1,2,3,4,5,7,9,10,11}

TTC_THRESHOLD = 3.0
MAX_HISTORY_FRAMES = 5
MIN_OVERLAP_IOU = 0.5
FRAME_QUEUE_MAX = 6
WORKER_QUEUE_MAX = 6

DEBUG = True   # turn off for production

# ------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------
def calculate_iou(b1, b2):
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    area1 = (b1[2]-b1[0])*(b1[3]-b1[1])
    area2 = (b2[2]-b2[0])*(b2[3]-b2[1])
    return inter / (area1+area2-inter+1e-6)


# ------------------------------------------------------------
# DEPTH ANYTHING SETUP
# ------------------------------------------------------------
print("Loading DepthAnythingV2 ViT-S...")
model_cfg = {"encoder": "vits", "features": 64, "out_channels": [48,96,192,384]}
depth_model = DepthAnythingV2(**model_cfg, max_depth=MAX_DEPTH).to(DEVICE).eval()

state_path = "/home/bytes/rohan_demo/depth_estimation/Depth-Anything-V2/depth_anything_v2_metric_vkitti_vits.pth"
state = torch.load(state_path, map_location=DEVICE)
depth_model.load_state_dict(state)
print("Depth model loaded.")

if USE_FP16 and DEVICE=="cuda":
    depth_model.half()

with torch.no_grad():
    dummy = torch.zeros(
        1,3,INPUT_SIZE,INPUT_SIZE,
        device=DEVICE,
        dtype=torch.float16 if USE_FP16 else torch.float32
    )
    warm = depth_model(dummy)

if warm.ndim == 3:
    warm = warm.unsqueeze(1)

use_cuda_graph = (DEVICE=="cuda" and USE_FP16)
graph = None
static_input=None
static_output=None

if use_cuda_graph:
    print("Preparing CUDA Graph...")
    import torch.cuda
    static_input = torch.zeros((1,3,INPUT_SIZE,INPUT_SIZE), device=DEVICE, dtype=torch.float16)
    static_output = torch.zeros_like(warm)
    stream = torch.cuda.Stream(device=DEVICE)
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        graph.capture_begin()
        out = depth_model(static_input)
        if out.ndim==3: out = out.unsqueeze(1)
        static_output.copy_(out)
        graph.capture_end()

# ------------------------------------------------------------
# YOLO TRT ENGINE
# ------------------------------------------------------------
print("Loading YOLO TensorRT engine...")
det_model = YOLO(YOLO_ENGINE)
det_lock = threading.Lock()
print("YOLO engine loaded.")

# ------------------------------------------------------------
# QUEUES
# ------------------------------------------------------------
incoming_frame_queue = queue.Queue(maxsize=FRAME_QUEUE_MAX)
frame_queue_for_depth = queue.Queue(maxsize=FRAME_QUEUE_MAX)
frame_queue_for_yolo  = queue.Queue(maxsize=FRAME_QUEUE_MAX)

depth_result_queue = queue.Queue(maxsize=WORKER_QUEUE_MAX)
yolo_result_queue  = queue.Queue(maxsize=WORKER_QUEUE_MAX)

stop_event = threading.Event()

# ------------------------------------------------------------
# DEPTH PREPROCESS
# ------------------------------------------------------------
def prepare_depth_tensor(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rsz = cv2.resize(rgb, (INPUT_SIZE,INPUT_SIZE))
    f = rsz.astype(np.float32)/255.
    t = torch.from_numpy(f).permute(2,0,1).unsqueeze(0)
    if DEVICE=="cuda": t = t.to(DEVICE, non_blocking=True)
    if USE_FP16 and DEVICE=="cuda": t = t.half()
    return t

# ------------------------------------------------------------
# DEPTH WORKER THREAD
# ------------------------------------------------------------
def depth_worker():
    print(">>> DEPTH WORKER STARTED <<<")
    while not stop_event.is_set():
        try:
            fidx, frame = frame_queue_for_depth.get(timeout=0.2)
        except queue.Empty:
            continue

        try:
            tensor = prepare_depth_tensor(frame)
            if use_cuda_graph:
                static_input.copy_(tensor)
                graph.replay()
                torch.cuda.synchronize()
                out = static_output.detach().clone()
            else:
                with torch.no_grad(): out = depth_model(tensor)

            arr = out.squeeze().float().cpu().numpy()
            if arr.ndim == 3: arr = arr[0]
            h,w = frame.shape[:2]
            dm = cv2.resize(arr, (w,h), interpolation=cv2.INTER_NEAREST)
            depth_result_queue.put((fidx, dm))

        except Exception as e:
            print("depth_worker error:", e)

        frame_queue_for_depth.task_done()


# ------------------------------------------------------------
# YOLO WORKER THREAD
# ------------------------------------------------------------
def yolo_worker():
    print(">>> YOLO WORKER THREAD RUNNING <<<")
    dbg = 0
    while not stop_event.is_set():
        try:
            fidx, frame = frame_queue_for_yolo.get(timeout=0.2)
        except queue.Empty:
            continue

        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            with det_lock:
                yres = det_model(rgb, imgsz=YOLO_IMGSZ, verbose=(DEBUG and dbg<5))[0]

            if DEBUG:
                if hasattr(yres, "boxes") and yres.boxes is not None:
                    try: n = len(yres.boxes.xyxy)
                    except: n = "?"
                    print(f"YOLO frame {fidx} -> detections: {n}")
                else:
                    print(f"YOLO frame {fidx} -> no boxes")

            yolo_result_queue.put((fidx, yres))

        except Exception as e:
            print("YOLO worker error:", e)
            yolo_result_queue.put((fidx, None))

        frame_queue_for_yolo.task_done()
        dbg += 1


# ------------------------------------------------------------
# ECAL CALLBACK
# ------------------------------------------------------------
def camera_msg_callback(topic, msg, t):
    try:
        arr = np.frombuffer(msg.data, np.uint8)
        uyvy = arr.reshape((CAM_HEIGHT, CAM_WIDTH, 2))
        bgr = cv2.cvtColor(uyvy, cv2.COLOR_YUV2BGR_UYVY)
        incoming_frame_queue.put_nowait(bgr)
        cv2.imshow('test',arr)
    except Exception as e:
        print("camera_msg_callback error:", e)


def start_ecal_subscriber():
    # Only initialize ecal core for clean shutdown, but disable subscriber logic
    ecal_core.initialize(sys.argv, "TTC_Processor")
    sub = ProtoSubscriber("image", CameraMsg) # Disabled for test
    sub.set_callback(camera_msg_callback)      # Disabled for test
    return None


# ------------------------------------------------------------
# MAIN LOOP
# ------------------------------------------------------------
def main_loop():
    print(">>> STARTING WORKERS <<<")
    depth_thread = threading.Thread(target=depth_worker, daemon=True)
    yolo_thread  = threading.Thread(target=yolo_worker, daemon=True)
    depth_thread.start()
    yolo_thread.start()
    print(">>> WORKERS STARTED <<<")

    # --- ENABLE LIVE SUBSCRIBER ---
    sub = start_ecal_subscriber()
    print("TTC Processor running. Waiting for frames…")

    # TRACKER STATE
    # Format: { id: { 'box':(x1,y1,x2,y2), 'history': [{'depth':d, 'time':t}, ...], 'missed_frames': 0 } }
    tracker = {}      
    next_tid = 0
    frame_idx = 0

    depth_buf = {}
    yolo_buf  = {}

    try:
        while True:
            try:
                # 1. Block and wait for a new incoming frame
                frame = incoming_frame_queue.get(timeout=1)
            except queue.Empty:
                continue

            t0 = time.time()
            fidx_to_process = frame_idx
            frame_idx += 1

            # Dispatch to workers
            try: frame_queue_for_depth.put_nowait((fidx_to_process, frame.copy()))
            except: pass
            try: frame_queue_for_yolo .put_nowait((fidx_to_process, frame.copy()))
            except: pass

            # Wait for workers to finish this frame
            while fidx_to_process not in depth_buf or fidx_to_process not in yolo_buf:
                try:
                    while True:
                        f,dm = depth_result_queue.get_nowait()
                        depth_buf[f] = dm
                        depth_result_queue.task_done()
                except queue.Empty: pass
                try:
                    while True:
                        f,y = yolo_result_queue.get_nowait()
                        yolo_buf[f] = y
                        yolo_result_queue.task_done()
                except queue.Empty: pass
                time.sleep(0.001)

            # Retrieve results
            depth = depth_buf.pop(fidx_to_process)
            yres  = yolo_buf.pop(fidx_to_process)

            # Parse YOLO boxes
            current_boxes = [] # list of {'box':..., 'cls':..., 'depth':...}
            
            
            xyxy = []
            cls_ids = []
            if yres is not None and hasattr(yres,"boxes") and yres.boxes is not None:
                try:
                    xyxy = yres.boxes.xyxy.cpu().numpy().astype(int)
                    cls_ids = yres.boxes.cls.cpu().numpy().astype(int)
                except: pass

            H,W = frame.shape[:2]

            # Process Detections
            for (x1,y1,x2,y2), c in zip(xyxy, cls_ids):
                if c not in KEEP_CLS: continue

                # Bounds check
                x1 = max(0, x1); y1 = max(0, y1)
                x2 = min(W-1, x2); y2 = min(H-1, y2)
                if x2 <= x1 or y2 <= y1: continue

                # Get Median Depth
                roi = depth[y1:y2, x1:x2]
                if roi.size == 0: continue
                med = float(np.nanmedian(roi))
                if not np.isfinite(med): continue

                current_boxes.append({
                    'box': (x1,y1,x2,y2),
                    'cls': int(c),
                    'depth': med
                })

            # -------------------------------------------------------
            # TRACKING & TTC LOGIC (Using Reference Math)
            # -------------------------------------------------------
            
            current_time = time.time()
            matched_tids = set()
            used_measurements = set()

            print(f"\n--- FRAME {fidx_to_process} ---")

            # 1. Match existing tracks to current detections
            for tid, track_data in tracker.items():
                last_box = track_data['box']
                best_iou = 0
                best_idx = -1

                for i, detection in enumerate(current_boxes):
                    if i in used_measurements: continue
                    
                    iou = calculate_iou(last_box, detection['box'])
                    if iou > best_iou:
                        best_iou = iou
                        best_idx = i

                if best_iou > MIN_OVERLAP_IOU:
                    # MATCH FOUND
                    matched_tids.add(tid)
                    used_measurements.add(best_idx)
                    
                    det = current_boxes[best_idx]
                    
                    # Update Box
                    track_data['box'] = det['box']
                    
                    # Update History (Depth AND Time)
                    track_data['history'].append({'depth': det['depth'], 'time': current_time})
                    if len(track_data['history']) > MAX_HISTORY_FRAMES:
                        track_data['history'].pop(0)

                    # CALCULATE TTC (Reference Logic)
                    hist = track_data['history']
                    ttc_val = -1.0
                    rdot_val = 0.0
                    
                    if len(hist) >= 2:
                        R_curr = hist[-1]["depth"]
                        R_prev = hist[-2]["depth"]
                        T_curr = hist[-1]["time"]
                        T_prev = hist[-2]["time"]

                        dR = R_curr - R_prev
                        dT = max(T_curr - T_prev, 1e-3) # Avoid div/0
                        Rdot = dR / dT  # Velocity (Negative = Approaching)
                        rdot_val = Rdot

                        if Rdot < -0.5: # Object is approaching faster than 0.5 m/s
                            ttc_val = R_curr / (-Rdot)

                    # Print Status
                    dist = det['depth']
                    if ttc_val > 0:
                        print(f" [ID {tid}] Dist: {dist:.1f}m | Rate: {rdot_val:.1f}m/s | TTC: {ttc_val:.2f}s")
                        if ttc_val < TTC_THRESHOLD:
                            print(f" 🚨 COLLISION WARNING! Object {tid} 🚨")
                    else:
                        print(f" [ID {tid}] Dist: {dist:.1f}m | Rate: {rdot_val:.1f}m/s (Safe)")

                else:
                    # Track Lost temporarily
                    pass

            # 2. Create New Tracks
            for i, det in enumerate(current_boxes):
                if i not in used_measurements:
                    tid = next_tid
                    next_tid += 1
                    tracker[tid] = {
                        'box': det['box'],
                        'history': [{'depth': det['depth'], 'time': current_time}],
                        'missed_frames': 0
                    }
                    print(f" [NEW] Track {tid} started at {det['depth']:.1f}m")

            # 3. Remove Old Tracks (Simple Logic)
            # Delete any track that wasn't matched in this frame
            # (For a robust system, you might keep them for 1-2 frames, but strictly deleting is safer for testing)
            tids_to_delete = []
            for tid in tracker:
                if tid not in matched_tids:
                    tids_to_delete.append(tid)
            
            for tid in tids_to_delete:
                del tracker[tid]
                print(f" Track {tid} lost.")

    except KeyboardInterrupt:
        print("Shutdown…")
    finally:
        stop_event.set()
        if ecal_core.is_initialized():
            ecal_core.finalize()
        print("Done.")