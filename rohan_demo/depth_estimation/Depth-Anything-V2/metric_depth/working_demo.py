import sys
import time
import cv2
import pickle
import numpy as np
import torch
import os
import math
import ecal.core.core as ecal_core
from ecal.core.subscriber import ProtoSubscriber
import warnings
warnings.filterwarnings("ignore")

# --- IMPORTS ---
import proto.camera_frame_pb2 as _data
from depth_anything_v2.dpt import DepthAnythingV2
from ultralytics import YOLO

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------
# === MODEL SETTINGS ===
YOLO_MODEL_PATH    = "yolov8s.pt" 
DEPTH_WEIGHTS_PATH = "/home/prakhar/restored_all/rohan_demo/depth_estimation/Depth-Anything-V2/depth_anything_v2_metric_vkitti_vits.pth"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
INPUT_SIZE  = 336
MAX_DEPTH   = 20.0 
YOLO_IMGSZ  = 640
KEEP_CLS    = {0, 1, 2, 3, 4, 5, 7} 

# === GEOMETRY & ALERT SETTINGS ===
CALIB_FILE = "calibration_data.npz"
EXTRINSICS_FILE = "camera_extrinsics.npz"

CAM_HEIGHT   = 1.0     
CAM_PITCH_DEG = 0.0
FX, FY, CX, CY = 1000.0, 1000.0, 960.0, 540.0

# Alert Thresholds
MIN_REL_SPEED = 0.5    
MAX_TTC       = 15.0   
TTC_ALERT     = 2.0    # Faster alert for scooter
TTC_WARNING   = 4.0    

# === SCOOTER ROI SETTINGS ===
LANE_WIDTH_M = 0.5     # Narrow width for Scooter
ROI_START_M  = 0.5     # Start checking closer
ROI_END_M    = 3.0     # Look ahead only 3m

# Motion Gating
MOTION_DURATION_THRESH = 0.5   
MOTION_PIXEL_THRESH    = 500   
MOTION_SENSITIVITY     = 25
FORCE_PROCESSING       = True  

# ------------------------------------------------------------
# 2. LOAD CALIBRATION
# ------------------------------------------------------------
if os.path.exists(CALIB_FILE) and os.path.exists(EXTRINSICS_FILE):
    try:
        calib = np.load(CALIB_FILE)
        ext = np.load(EXTRINSICS_FILE)
        
        mtx = calib['camera_matrix']
        FX, FY = mtx[0, 0], mtx[1, 1]
        CX, CY = mtx[0, 2], mtx[1, 2]
        
        CAM_HEIGHT = float(ext['height'])
        CAM_PITCH_DEG = float(ext['pitch'])
        
        print(f"✅ Loaded Config: H={CAM_HEIGHT:.2f}m | Pitch={CAM_PITCH_DEG:.2f}° | Fx={FX:.0f}")
    except:
        print("⚠️ Error loading calibration. Using defaults.")
else:
    print("⚠️ Warning: Calibration files not found. Using defaults.")

PITCH_RAD = math.radians(CAM_PITCH_DEG)

# ------------------------------------------------------------
# 3. HELPER FUNCTIONS
# ------------------------------------------------------------
def get_y_pixel_from_distance(distance_m):
    """Calculates pixel row (v) for a specific distance on the floor."""
    if distance_m <= 0: return int(CY * 2)
    alpha = math.atan(CAM_HEIGHT / distance_m)
    theta_pixel = -alpha - PITCH_RAD
    v = CY - FY * math.tan(theta_pixel)
    return int(v)

def load_models():
    print(f"Loading Models on {DEVICE}...")
    
    model_cfg = {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]}
    depth_model = DepthAnythingV2(**model_cfg, max_depth=MAX_DEPTH)
    depth_model.load_state_dict(torch.load(DEPTH_WEIGHTS_PATH, map_location=DEVICE))
    depth_model = depth_model.to(DEVICE).eval()
    if DEVICE == "cuda": depth_model.half()
    
    print(f"Loading YOLO: {YOLO_MODEL_PATH}")
    yolo_model = YOLO(YOLO_MODEL_PATH) 
    
    return depth_model, yolo_model

def iou_xyxy(box1, box2):
    x1 = max(box1[0], box2[0]); y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2]); y2 = min(box1[3], box2[3])
    inter_w = max(0, x2 - x1); inter_h = max(0, y2 - y1)
    if inter_w * inter_h <= 0: return 0.0
    area1 = (box1[2]-box1[0])*(box1[3]-box1[1])
    area2 = (box2[2]-box2[0])*(box2[3]-box2[1])
    return (inter_w * inter_h) / (area1 + area2 - (inter_w * inter_h))

# ------------------------------------------------------------
# 4. MAIN LOOP
# ------------------------------------------------------------
if __name__ == "__main__":
    ecal_core.initialize("scooter_adas_v2")
    sub = ProtoSubscriber("image", _data.Data)
    
    depth_model, yolo_model = load_models()
    
    prev_time = 0.0
    prev_detections = []
    prev_gray_roi = None
    is_processing_active = False
    
    print("Waiting for stream...")

    while ecal_core.ok():
        ret, msg, time_sent = sub.receive(100)

        if ret > 0:
            try:
                frame_raw = pickle.loads(msg.data)
                if frame_raw is None: continue

                # Standard Crop logic
                H_raw, W_raw = frame_raw.shape[:2]
                if W_raw > 1000:
                    frame = frame_raw[0:1080, 0:1920]
                else:
                    frame = frame_raw
                
                H, W = frame.shape[:2]
                curr_sys_time = time.time()

                # --- BUILD SCOOTER TRAPEZOID ---
                roi_bot_y = get_y_pixel_from_distance(ROI_START_M)
                roi_top_y = get_y_pixel_from_distance(ROI_END_M)
                
                roi_bot_y = max(0, min(H, roi_bot_y))
                roi_top_y = max(0, min(H, roi_top_y))
                
                roi_bot_w = int((LANE_WIDTH_M * FX) / ROI_START_M)
                roi_top_w = int((LANE_WIDTH_M * FX) / ROI_END_M)

                tl = (int(CX - roi_top_w/2), roi_top_y)
                tr = (int(CX + roi_top_w/2), roi_top_y)
                br = (int(CX + roi_bot_w/2), roi_bot_y)
                bl = (int(CX - roi_bot_w/2), roi_bot_y)
                
                roi_poly = np.array([tl, tr, br, bl], np.int32).reshape((-1, 1, 2))

                # --- MOTION GATING ---
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                mask = np.zeros_like(gray)
                cv2.fillPoly(mask, [roi_poly], 255)
                masked_gray = cv2.bitwise_and(gray, gray, mask=mask)

                motion_detected = False
                if prev_gray_roi is not None:
                    delta = cv2.absdiff(prev_gray_roi, masked_gray)
                    _, thresh = cv2.threshold(delta, MOTION_SENSITIVITY, 255, cv2.THRESH_BINARY)
                    if np.count_nonzero(thresh) > MOTION_PIXEL_THRESH:
                        motion_detected = True
                prev_gray_roi = masked_gray

                if motion_detected or FORCE_PROCESSING:
                    is_processing_active = True
                else:
                    is_processing_active = False
                    prev_detections = []

                # --- AI PROCESSING ---
                fps = 0.0
                min_frame_ttc = 999.0
                
                # Draw Scooter Path (Gray outline)
                cv2.polylines(frame, [roi_poly], isClosed=True, color=(100, 100, 100), thickness=2)

                # Prepare ROI Mask for Overlap Calculation
                roi_mask_full = np.zeros((H, W), dtype=np.uint8)
                cv2.fillPoly(roi_mask_full, [roi_poly], 255)
                roi_area_pixels = cv2.countNonZero(roi_mask_full)
                if roi_area_pixels == 0: roi_area_pixels = 1 # Avoid div/0

                if is_processing_active:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    
                    # Depth
                    d_input = cv2.resize(rgb, (INPUT_SIZE, INPUT_SIZE)).astype(np.float32) / 255.0
                    d_tensor = torch.from_numpy(d_input).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
                    if DEVICE == "cuda": d_tensor = d_tensor.half()
                    with torch.no_grad(): depth_out = depth_model(d_tensor)
                    metric_depth_map = cv2.resize(depth_out.squeeze().float().cpu().numpy(), (W, H), interpolation=cv2.INTER_NEAREST)

                    # YOLO
                    y_results = yolo_model(rgb, imgsz=YOLO_IMGSZ, verbose=False)[0]

                    # Logic
                    dt = curr_sys_time - prev_time if prev_time != 0 else 0.0
                    fps = 1.0 / dt if dt > 0 else 0.0
                    prev_time = curr_sys_time
                    
                    current_detections = []

                    if y_results.boxes is not None:
                        boxes = y_results.boxes.xyxy.cpu().numpy().astype(int)
                        clss  = y_results.boxes.cls.cpu().numpy().astype(int)
                        confs = y_results.boxes.conf.cpu().numpy()

                        for (x1, y1, x2, y2), cls_id, conf in zip(boxes, clss, confs):
                            if cls_id not in KEEP_CLS or conf < 0.4: continue
                            if x2 <= x1 or y2 <= y1: continue

                            # --- 1. HYBRID ROI CHECK (15% Feature) ---
                            # Clamp coordinates for safe slicing
                            sx1, sy1 = max(0, x1), max(0, y1)
                            sx2, sy2 = min(W, x2), min(H, y2)
                            
                            box_area = (sx2 - sx1) * (sy2 - sy1)
                            if box_area <= 0: continue

                            # Slice the ROI mask to check overlap
                            mask_slice = roi_mask_full[sy1:sy2, sx1:sx2]
                            intersection_area = cv2.countNonZero(mask_slice)
                            
                            overlap_ratio_box = intersection_area / box_area
                            overlap_ratio_roi = intersection_area / roi_area_pixels

                            # Center Point Check (Legacy)
                            obj_cx = (x1 + x2) // 2
                            obj_cy = y2 
                            center_in_roi = cv2.pointPolygonTest(roi_poly, (float(obj_cx), float(obj_cy)), False) >= 0

                            # FINAL DECISION: Is this object "In the Lane"?
                            # True if: Center is inside OR >15% of box inside OR >50% of lane blocked
                            is_in_roi = (center_in_roi) or (overlap_ratio_box > 0.15) or (overlap_ratio_roi > 0.5)

                            # --- 2. DEPTH & TTC ---
                            roi_d = metric_depth_map[y1:y2, x1:x2]
                            if roi_d.size == 0: continue
                            obj_dist = float(np.nanmedian(roi_d))
                            
                            if obj_dist <= 0.3 or obj_dist > MAX_DEPTH: continue

                            ttc_val = None
                            final_dist = obj_dist 

                            # Only Calculate TTC if object is truly "In Lane" (Filtered)
                            if is_in_roi and dt > 0 and len(prev_detections) > 0:
                                best_iou = 0.0; best_prev = None
                                for prev_det in prev_detections:
                                    if prev_det["cls"] != cls_id: continue
                                    iou_val = iou_xyxy(prev_det["box"], [x1, y1, x2, y2])
                                    if iou_val > best_iou: best_iou = iou_val; best_prev = prev_det

                                if best_prev is not None and best_iou > 0.3:
                                    final_dist = (0.7 * obj_dist) + (0.3 * best_prev["dist"])
                                    rel_speed = (best_prev["dist"] - final_dist) / dt
                                    
                                    if rel_speed > MIN_REL_SPEED:
                                        ttc = final_dist / rel_speed
                                        if 0.0 < ttc < MAX_TTC:
                                            ttc_val = ttc
                                            if ttc_val < min_frame_ttc: min_frame_ttc = ttc_val

                            current_detections.append({"box": [x1, y1, x2, y2], "cls": cls_id, "dist": final_dist})

                            # --- 3. DRAWING ---
                            # Blue = Safe/Outside, Green = In Lane, Red/Yellow = Alert
                            color = (255, 100, 0) # Default Blue-ish for "Ignored"
                            
                            if is_in_roi:
                                color = (0, 255, 0) # Green (Valid Target)
                                if ttc_val is not None:
                                    if ttc_val < TTC_ALERT: color = (0, 0, 255) # Red
                                    elif ttc_val < TTC_WARNING: color = (0, 255, 255) # Yellow

                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                            
                            label = f"{yolo_model.names[int(cls_id)]} {final_dist:.1f}m"
                            if ttc_val: label += f" TTC:{ttc_val:.1f}s"
                            cv2.putText(frame, label, (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                    prev_detections = current_detections

                    # --- ORIGINAL HUD STYLE ---
                    # 1. Green Lane Overlay
                    overlay = frame.copy()
                    cv2.fillPoly(overlay, [roi_poly], (0, 50, 0)) 
                    cv2.addWeighted(overlay, 0.1, frame, 0.9, 0, frame)

                    # 2. Top-Right Status Box
                    status_text = "SAFE"; status_color = (0, 255, 0); bg_color = (0, 100, 0)
                    if min_frame_ttc < TTC_ALERT:
                        status_text = "CRITICAL ALERT!"; status_color = (255, 255, 255); bg_color = (0, 0, 255)
                    elif min_frame_ttc < TTC_WARNING:
                        status_text = "WARNING"; status_color = (0, 0, 0); bg_color = (0, 255, 255)

                    cv2.rectangle(frame, (W-340, 10), (W-20, 60), bg_color, -1)
                    cv2.rectangle(frame, (W-340, 10), (W-20, 60), (255, 255, 255), 2)
                    cv2.putText(frame, status_text, (W-300, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
                    cv2.putText(frame, f"FPS: {int(fps)}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

                else:
                    # --- STANDBY STYLE ---
                    cv2.putText(frame, "STANDBY - NO MOTION", (W//2 - 150, H//2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (150, 150, 150), 2)
                    overlay = frame.copy()
                    cv2.fillPoly(overlay, [roi_poly], (50, 50, 50)) 
                    cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

                cv2.imshow("Scooter ADAS v2", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'): break

            except Exception as e:
                print(f"Error: {e}")

    cv2.destroyAllWindows()
    ecal_core.finalize()