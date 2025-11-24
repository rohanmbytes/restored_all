import sys
import time
import cv2
import pickle
import numpy as np
import torch
import ecal.core.core as ecal_core
from ecal.core.subscriber import ProtoSubscriber
import warnings
warnings.filterwarnings("ignore")

# --- IMPORTS ---
import proto.camera_frame_pb2 as _data
from depth_anything_v2.dpt import DepthAnythingV2
from ultralytics import YOLO

# ------------------------------------------------------------
# CONFIGURATION (Values kept exactly as requested)
# ------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Paths
DEPTH_WEIGHTS_PATH = "/home/prakhar/restored_all/rohan_demo/depth_estimation/Depth-Anything-V2/depth_anything_v2_metric_vkitti_vits.pth"
YOLO_ENGINE_PATH   = "yolov8s.engine" 

# Model Settings
INPUT_SIZE  = 336
MAX_DEPTH   = 20.0 
YOLO_IMGSZ  = 640
KEEP_CLS    = {0, 1, 2, 3, 4, 5, 7}

# TTC & Alert Settings
MIN_REL_SPEED = 0.5
MAX_TTC       = 15.0
MIN_DIST      = 0.5
TTC_ALERT     = 2.5
TTC_WARNING   = 5.0

# Motion Gating Settings
MOTION_DURATION_THRESH = 0.5   
MOTION_PIXEL_THRESH    = 500   
MOTION_SENSITIVITY     = 25    

# --- PHYSICAL CAMERA SETUP ---
CAM_HEIGHT   = 1.0     
CAM_FOV      = 78
LANE_WIDTH_M = 1.0

# --- ROI SETTINGS ---
ROI_START_M  = 1.0     
ROI_END_M    = 5.0     


def load_models():
    print(f"Loading Models on {DEVICE}...")
    model_cfg = {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]}
    depth_model = DepthAnythingV2(**model_cfg, max_depth=MAX_DEPTH)
    depth_model.load_state_dict(torch.load(DEPTH_WEIGHTS_PATH, map_location=DEVICE))
    depth_model = depth_model.to(DEVICE).eval()
    if DEVICE == "cuda": depth_model.half()
    
    try:
        yolo_model = YOLO(YOLO_ENGINE_PATH)
    except:
        print("Engine not found, loading PT...")
        yolo_model = YOLO("yolov8s.pt")
    
    print("Models Loaded.")
    return depth_model, yolo_model

def iou_xyxy(box1, box2):
    x1 = max(box1[0], box2[0]); y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2]); y2 = min(box1[3], box2[3])
    inter_w = max(0, x2 - x1); inter_h = max(0, y2 - y1)
    if inter_w * inter_h <= 0: return 0.0
    area1 = (box1[2]-box1[0])*(box1[3]-box1[1])
    area2 = (box2[2]-box2[0])*(box2[3]-box2[1])
    return (inter_w * inter_h) / (area1 + area2 - (inter_w * inter_h))

def get_y_pixel_from_distance(distance_m, frame_height, cam_height_m, fov_deg):
    if distance_m <= 0: return frame_height
    f_y = (frame_height / 2) / np.tan(np.deg2rad(fov_deg / 2))
    c_y = frame_height / 2 
    pixel_y = int((f_y * cam_height_m) / distance_m + c_y)
    return max(0, min(frame_height, pixel_y))

if __name__ == "__main__":
    ecal_core.initialize("obj_det_depth_ttc_viewer")
    sub = ProtoSubscriber("image", _data.Data)
    
    depth_model, yolo_model = load_models()
    
    prev_time = 0.0
    prev_detections = []
    
    # Motion Logic State
    prev_gray_roi = None
    motion_start_time = None
    is_processing_active = False

    print("Waiting for frames (REAR COLLISION MODE)...")

    while ecal_core.ok():
        ret, msg, time_sent = sub.receive(100)

        if ret > 0:
            try:
                frame = pickle.loads(msg.data)
                if frame is None: continue
                
                # --- STEP 1: READ SHAPE ---
                H, W = frame.shape[:2]
                
                # --- STEP 2: CROP FIRST (Fix Green Ghost) ---
                # We fix the resolution BEFORE flipping to avoid moving the valid image out of frame
                if W > 1000: 
                    frame = frame[0:720, 0:1080] # Force crop to standard VGA

                # --- STEP 3: FLIP SECOND (Mirror View) ---
                # Now that we have the clean 640x480 image, we mirror it for rear view
                frame = cv2.flip(frame, 1)

                # --- STEP 4: FINAL SHAPE UPDATE ---
                # Ensure H and W are correct for the ROI calculations below
                H, W = frame.shape[:2] 
                
                curr_sys_time = time.time()
               

                # --- 1. BUILD TRAPEZOID ROI ---
                roi_bot_y = get_y_pixel_from_distance(ROI_START_M, H, CAM_HEIGHT, CAM_FOV)
                roi_top_y = get_y_pixel_from_distance(ROI_END_M, H, CAM_HEIGHT, CAM_FOV)
                
                f_x = (W / 2) / np.tan(np.deg2rad(CAM_FOV / 2))
                roi_bot_w = min(W - 10, int((LANE_WIDTH_M * f_x) / ROI_START_M))
                roi_top_w = min(W - 10, int((LANE_WIDTH_M * f_x) / ROI_END_M))

                tl = (int((W - roi_top_w)/2), roi_top_y)
                tr = (int((W + roi_top_w)/2), roi_top_y)
                br = (int((W + roi_bot_w)/2), roi_bot_y)
                bl = (int((W - roi_bot_w)/2), roi_bot_y)
                roi_poly = np.array([tl, tr, br, bl], np.int32).reshape((-1, 1, 2))

                # --- 2. MOTION DETECTION ---
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                mask = np.zeros_like(gray)
                cv2.fillPoly(mask, [roi_poly], 255)
                masked_gray = cv2.bitwise_and(gray, gray, mask=mask)

                motion_detected = False
                
                if prev_gray_roi is not None:
                    delta = cv2.absdiff(prev_gray_roi, masked_gray)
                    _, thresh = cv2.threshold(delta, MOTION_SENSITIVITY, 255, cv2.THRESH_BINARY)
                    motion_pixels = np.count_nonzero(thresh)
                    if motion_pixels > MOTION_PIXEL_THRESH:
                        motion_detected = True
                
                prev_gray_roi = masked_gray

                # --- 3. TIMER LOGIC ---
                if motion_detected:
                    if motion_start_time is None:
                        motion_start_time = curr_sys_time
                    elapsed = curr_sys_time - motion_start_time
                    if elapsed >= MOTION_DURATION_THRESH:
                        is_processing_active = True
                else:
                    motion_start_time = None
                    is_processing_active = False
                    prev_detections = [] 

                # --- 4. HEAVY PROCESSING ---
                fps = 0.0
                min_frame_ttc = 999.0 
                
                cv2.polylines(frame, [roi_poly], isClosed=True, color=(100, 100, 100), thickness=2)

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

                    dt = curr_sys_time - prev_time if prev_time != 0 else 0.0
                    fps = 1.0 / dt if dt > 0 else 0.0
                    prev_time = curr_sys_time
                    
                    current_detections = []

                    if y_results.boxes is not None:
                        xyxy_list = y_results.boxes.xyxy.cpu().numpy().astype(int)
                        cls_list  = y_results.boxes.cls.cpu().numpy().astype(int)
                        conf_list = y_results.boxes.conf.cpu().numpy()

                        for (x1, y1, x2, y2), cls_id, conf in zip(xyxy_list, cls_list, conf_list):
                            if cls_id not in KEEP_CLS: continue
                            if conf < 0.4: continue
                            
                            x1, y1 = max(0, x1), max(0, y1); x2, y2 = min(W, x2), min(H, y2)
                            if x2 <= x1 or y2 <= y1: continue

                            obj_cx = (x1 + x2) // 2; obj_cy = y2  
                            is_in_roi = cv2.pointPolygonTest(roi_poly, (float(obj_cx), float(obj_cy)), False) >= 0

                            roi = metric_depth_map[y1:y2, x1:x2]
                            if roi.size == 0: continue
                            obj_dist = float(np.nanmedian(roi))
                            
                            if not np.isfinite(obj_dist) or obj_dist <= MIN_DIST or obj_dist > MAX_DEPTH: continue

                            ttc_val = None
                            final_dist = obj_dist 

                            if is_in_roi and dt > 0 and len(prev_detections) > 0:
                                best_iou = 0.0; best_prev = None
                                for prev_det in prev_detections:
                                    if prev_det["cls"] != cls_id: continue
                                    iou_val = iou_xyxy(prev_det["box"], [x1, y1, x2, y2])
                                    if iou_val > best_iou: best_iou = iou_val; best_prev = prev_det

                                if best_prev is not None and best_iou > 0.3:
                                    prev_dist = best_prev["dist"]
                                    smoothed_dist = (0.6 * obj_dist) + (0.4 * prev_dist)
                                    final_dist = smoothed_dist 
                                    
                                    # LOGIC NOTE: positive speed = distance reducing.
                                    # This works for both Front (I catch them) and Rear (They catch me).
                                    rel_speed = (prev_dist - final_dist) / dt
                                    
                                    if rel_speed > MIN_REL_SPEED:
                                        ttc = final_dist / rel_speed
                                        if 0.0 < ttc < MAX_TTC:
                                            ttc_val = ttc
                                            if ttc_val < min_frame_ttc: min_frame_ttc = ttc_val

                            current_detections.append({"box": [x1, y1, x2, y2], "cls": cls_id, "dist": final_dist})

                            color = (255, 0, 0) if not is_in_roi else (0, 255, 0)
                            if is_in_roi and ttc_val is not None:
                                if ttc_val < TTC_ALERT: color = (0, 0, 255)
                                elif ttc_val < TTC_WARNING: color = (0, 255, 255)

                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                            label = f"{yolo_model.names[int(cls_id)]} {final_dist:.1f}m"
                            if ttc_val: label += f" TTC:{ttc_val:.1f}s"
                            cv2.putText(frame, label, (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                    prev_detections = current_detections
                    
                    overlay = frame.copy()
                    cv2.fillPoly(overlay, [roi_poly], (0, 50, 0)) 
                    cv2.addWeighted(overlay, 0.1, frame, 0.9, 0, frame)

                    # --- LOGIC CHANGE 2: UPDATE HUD LABELS FOR REAR CONTEXT ---
                    status_text = "REAR CLEAR"; status_color = (0, 255, 0); bg_color = (0, 100, 0)
                    if min_frame_ttc < TTC_ALERT:
                        status_text = "REAR COLLISION ALERT!"; status_color = (255, 255, 255); bg_color = (0, 0, 255)
                    elif min_frame_ttc < TTC_WARNING:
                        status_text = "APPROACHING FAST"; status_color = (0, 0, 0); bg_color = (0, 255, 255)

                    cv2.rectangle(frame, (W-340, 10), (W-20, 60), bg_color, -1)
                    cv2.rectangle(frame, (W-340, 10), (W-20, 60), (255, 255, 255), 2)
                    cv2.putText(frame, status_text, (W-330, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
                    cv2.putText(frame, f"FPS: {int(fps)}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                    
                else:
                    cv2.putText(frame, "REAR MONITOR - STANDBY", (W//2 - 220, H//2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (150, 150, 150), 2)
                    
                    overlay = frame.copy()
                    cv2.fillPoly(overlay, [roi_poly], (50, 50, 50)) 
                    cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
                    
                    if motion_start_time is not None:
                        elapsed = curr_sys_time - motion_start_time
                        prog = min(1.0, elapsed / MOTION_DURATION_THRESH)
                        bar_w = 200
                        cv2.rectangle(frame, (W//2 - 100, H//2 + 20), (W//2 + 100, H//2 + 40), (50,50,50), -1)
                        cv2.rectangle(frame, (W//2 - 100, H//2 + 20), (W//2 - 100 + int(bar_w * prog), H//2 + 40), (0,255,0), -1)

                cv2.imshow("ADAS - Rear Collision Alert", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'): break

            except Exception as e:
                print(f"Error: {e}")

    cv2.destroyAllWindows()
    ecal_core.finalize()