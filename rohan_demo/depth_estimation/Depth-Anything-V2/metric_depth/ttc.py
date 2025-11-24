import cv2
import torch
import numpy as np
import time
from ultralytics import YOLO
from depth_anything_v2.dpt import DepthAnythingV2

# --------------------
# CONFIG
# --------------------
VIDEO_PATH = "/home/bytes/rohan_demo/Driving_Dataset.mp4"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FRAME_RATE = 30

INPUT_SIZE = 336
MAX_DEPTH = 80.0
USE_FP16 = True

YOLO_WEIGHTS = "/home/bytes/rohan_demo/depth_estimation/Depth-Anything-V2/metric_depth/yolov8n.pt"
YOLO_IMGSZ = 480
YOLO_SKIP = 3

KEEP_CLS = {0, 1, 2, 3, 5, 7}

TTC_THRESHOLD = 3.0
MAX_HISTORY_FRAMES = 5
MIN_OVERLAP_IOU = 0.5

# --------------------
# HELPERS
# --------------------
def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    return intersection / (union + 1e-6)

def ttc_color(ttc_val):
    if ttc_val < 0 or ttc_val > TTC_THRESHOLD * 2:
        return (0, 255, 0)
    elif ttc_val < TTC_THRESHOLD:
        return (0, 0, 255)
    else:
        return (0, 255, 255)

# --------------------
# LOAD DEPTH MODEL
# --------------------
print("Loading DepthAnythingV2 ViT-S...")
model_configs = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]}
}
depth_model = DepthAnythingV2(**{**model_configs["vits"], "max_depth": MAX_DEPTH}).to(DEVICE).eval()

STATE_PATH = "/home/bytes/rohan_demo/depth_estimation/Depth-Anything-V2/depth_anything_v2_metric_vkitti_vits.pth"
state = torch.load(STATE_PATH, map_location=DEVICE)
depth_model.load_state_dict(state)
print("Depth model loaded.")

# warmup
with torch.no_grad():
    dummy = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE, device=DEVICE)
    depth_model(dummy)

# --------------------
# LOAD YOLO
# --------------------
print("Loading YOLOv8n...")
det_model = YOLO(YOLO_WEIGHTS)
print("YOLO loaded.")

# --------------------
# VIDEO
# --------------------
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise RuntimeError("Failed to open video")

fps_file = cap.get(cv2.CAP_PROP_FPS)
if fps_file > 0:
    FRAME_RATE = fps_file

DT = 1.0 / FRAME_RATE
print(f"FPS: {FRAME_RATE}")

prev_boxes = None
prev_cls = None
prev_track_ids = None
tracker = {}
next_tracker_id = 0

cached_detections = []
sorted_data = []

frame_idx = 0
current_time = 0.0

# --------------------
# MAIN LOOP
# --------------------
while True:
    ok, frame = cap.read()
    if not ok:
        break

    t0 = time.time()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    current_time += DT

    # ---- DEPTH ----
    with torch.no_grad():
        if USE_FP16 and DEVICE == "cuda":
            with torch.amp.autocast("cuda"):
                depth = depth_model.infer_image(rgb, INPUT_SIZE)
        else:
            depth = depth_model.infer_image(rgb, INPUT_SIZE)

    if isinstance(depth, torch.Tensor):
        depth = depth.squeeze().cpu().numpy()
    depth = depth.astype(np.float32)

    if depth.shape[:2] != frame.shape[:2]:
        depth = cv2.resize(depth, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)

    # ---- YOLO every N frames ----
    run_yolo = (frame_idx % YOLO_SKIP == 0)

    if run_yolo:
        yres = det_model(frame, imgsz=YOLO_IMGSZ, verbose=False)[0]
        boxes = getattr(yres, "boxes", None)

        new_boxes, new_cls, new_depths = [], [], []

        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy().astype(int)
            cls = boxes.cls.cpu().numpy().astype(int)
        else:
            xyxy = np.empty((0,4), dtype=int)
            cls = np.array([], dtype=int)

        for (x1, y1, x2, y2), c in zip(xyxy, cls):
            if c not in KEEP_CLS:
                continue

            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(frame.shape[1]-1, x2); y2 = min(frame.shape[0]-1, y2)
            if x2 > x1 and y2 > y1:
                sub = depth[y1:y2, x1:x2]
                if sub.size:
                    med_depth = float(np.nanmedian(sub))
                    new_boxes.append((x1, y1, x2, y2))
                    new_cls.append(int(c))
                    new_depths.append(med_depth)

        # ---- TRACKING ----
        current_tracker = {}

        if prev_boxes is not None and len(prev_boxes) > 0 and len(new_boxes) > 0:
            matched_prev = [False] * len(prev_boxes)

            for i, new_box in enumerate(new_boxes):
                best_iou, best_prev = -1, -1

                for j, prev_box in enumerate(prev_boxes):
                    iou = calculate_iou(new_box, prev_box)
                    if iou > MIN_OVERLAP_IOU and iou > best_iou and not matched_prev[j]:
                        best_iou = iou
                        best_prev = j

                if best_prev != -1:
                    old_id = prev_track_ids[best_prev]
                    current_tracker[i] = {"id": old_id, "history": tracker[old_id]["history"]}
                    matched_prev[best_prev] = True
                else:
                    current_tracker[i] = {"id": next_tracker_id, "history": []}
                    next_tracker_id += 1
        else:
            for i in range(len(new_boxes)):
                current_tracker[i] = {"id": next_tracker_id, "history": []}
                next_tracker_id += 1

        # ---- Update History ----
        new_tracker = {}
        for i, data in current_tracker.items():
            tid = data["id"]
            hist = data["history"]

            hist.append({"depth": new_depths[i], "time": current_time})
            if len(hist) > MAX_HISTORY_FRAMES:
                hist.pop(0)

            new_tracker[tid] = {
                "id": tid,
                "box": new_boxes[i],
                "cls": new_cls[i],
                "depth": new_depths[i],
                "history": hist,
                "ttc": None
            }

        # ---- TTC ----
        for tid, d in new_tracker.items():
            hist = d["history"]
            if len(hist) >= 2:
                R_curr = hist[-1]["depth"]
                R_prev = hist[-2]["depth"]
                T_curr = hist[-1]["time"]
                T_prev = hist[-2]["time"]

                dR = R_curr - R_prev
                dT = max(T_curr - T_prev, 1e-3)
                Rdot = dR / dT

                if Rdot < 0:
                    d["ttc"] = R_curr / (-Rdot)
                else:
                    d["ttc"] = -1.0

        tracker = new_tracker

        if new_tracker:
            sorted_data = sorted(new_tracker.values(), key=lambda x: x["box"][0])
            prev_boxes = np.array([d["box"] for d in sorted_data])
            prev_track_ids = [d["id"] for d in sorted_data]
            prev_cls = np.array([d["cls"] for d in sorted_data])
            cached_detections = sorted_data
        else:
            prev_boxes = prev_track_ids = prev_cls = None
            cached_detections = []

    # ---- VIS ----
    vis = frame.copy()

    for d in cached_detections:
        x1, y1, x2, y2 = d["box"]
        c = d["cls"]
        depth_val = d["depth"]
        ttc = d["ttc"]

        if ttc is not None and ttc != -1.0 and ttc < TTC_THRESHOLD:
            status = f"TTC: {ttc:.2f}s - DANGER"
            color = ttc_color(ttc)
        elif ttc is not None and ttc != -1.0:
            status = f"TTC: {ttc:.2f}s - CAUTION"
            color = ttc_color(ttc)
        else:
            status = f"Safe: {depth_val:.2f}m"
            color = (0,255,0)

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = det_model.names[c]
        cv2.putText(vis, f"ID {d['id']} - {label}", (x1, max(20, y1-26)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(vis, status, (x1, max(20, y1-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    fps = 1.0 / (time.time() - t0 + 1e-8)
    cv2.putText(vis, f"FPS: {fps:.2f}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0,255,0), 2)
    cv2.putText(vis, f"TTC Threshold: {TTC_THRESHOLD:.1f}s", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

    cv2.imshow("Metric Depth + TTC", vis)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    frame_idx += 1

cap.release()
cv2.destroyAllWindows()
