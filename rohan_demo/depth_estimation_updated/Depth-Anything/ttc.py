import os
import cv2
import torch
import numpy as np
import csv
from ultralytics import YOLO
from torchvision.transforms import Compose
from depth_anything.dpt import DepthAnything
from depth_anything.util.transform import Resize, NormalizeImage, PrepareForNet

# ============================================================
# CONFIG — EDIT THESE PATHS
# ============================================================
VIDEO_PATH   = "/home/bytes/rohan_demo/Driving_Dataset.mp4"
WEIGHTS_PATH = "/home/bytes/rohan_demo/depth_estimation_updated/Depth-Anything/depth_anything_vits14.pth"
YOLO_MODEL   = "yolov8n.pt"
CSV_PATH     = "ttc_log.csv"

# If DepthAnything outputs larger=closer → True
DEPTH_NEAR_IS_LARGER = True

INFER_W, INFER_H = 640, 360

# ============================================================
# CSV SETUP
# ============================================================
with open(CSV_PATH, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "frame", "class_id", "label",
        "x1", "y1", "x2", "y2",
        "depth", "depth_rate", "TTC"
    ])

# ============================================================
# SANITY CHECKS
# ============================================================
if not os.path.isfile(VIDEO_PATH):
    raise FileNotFoundError(f"VIDEO_PATH not found: {VIDEO_PATH}")
if not os.path.isfile(WEIGHTS_PATH):
    raise FileNotFoundError(f"WEIGHTS_PATH not found: {WEIGHTS_PATH}")

print("=== CUDA / GPU CHECK ===")
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# Load DepthAnything V1
# ============================================================
encoder = "vits"
model_configs = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
}

print("\nLoading DepthAnything V1…")
depth_model = DepthAnything(model_configs[encoder])
state = torch.load(WEIGHTS_PATH, map_location=device)
depth_model.load_state_dict(state)
depth_model = depth_model.to(device).eval()
if device.type == "cuda":
    depth_model = depth_model.half()

transform = Compose([
    Resize(
        width=320, height=320,
        resize_target=False,
        keep_aspect_ratio=True,
        ensure_multiple_of=14,
        resize_method="lower_bound",
        image_interpolation_method=cv2.INTER_CUBIC
    ),
    NormalizeImage(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
    PrepareForNet(),
])

# ============================================================
# Load YOLOv8 + colors
# ============================================================
print("\nLoading YOLOv8…")
yolo = YOLO(YOLO_MODEL)

np.random.seed(42)
CLASS_COLORS = {i: tuple(np.random.randint(0,255,3).tolist()) for i in range(200)}

# ============================================================
# TTC function
# ============================================================
def compute_ttc(depth_map, box, prev_D, fps, near_is_larger=True):
    x1, y1, x2, y2 = map(int, box)
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(depth_map.shape[1], x2); y2 = min(depth_map.shape[0], y2)

    if x2 <= x1 or y2 <= y1:
        return float("inf"), prev_D

    crop = depth_map[y1:y2, x1:x2]
    if crop.size < 50:
        return float("inf"), prev_D

    h, w = crop.shape
    cx1 = int(w * 0.25)
    cx2 = int(w * 0.75)
    cy1 = int(h * 0.25)
    cy2 = int(h * 0.75)
    core = crop[cy1:cy2, cx1:cx2] if (cx2 > cx1 and cy2 > cy1) else crop

    D = float(np.median(core))
    if prev_D is None or np.isnan(D):
        return float("inf"), D

    dD_dt = (D - prev_D) * fps

    approaching = (dD_dt > 0) if near_is_larger else (dD_dt < 0)
    if not approaching:
        return float("inf"), D

    denom = dD_dt if near_is_larger else -dD_dt
    if abs(denom) < 1e-6:
        return float("inf"), D

    TTC = D / denom
    if TTC < 0:
        TTC = float("inf")

    return float(TTC), D


# ============================================================
# Depth history tracking
# ============================================================
prev_depth = {}

def make_key(cls, box):
    x1, y1, x2, y2 = box
    cx = int((x1+x2)/2 // 20)
    cy = int((y1+y2)/2 // 20)
    return (int(cls), cx, cy)

# ============================================================
# Video Loop
# ============================================================
cap = cv2.VideoCapture(VIDEO_PATH)
prev_tick = cv2.getTickCount()
fps_smooth = 0.0

while True:
    ok, frame_bgr = cap.read()
    if not ok:
        break

    frame_bgr = cv2.resize(frame_bgr, (INFER_W, INFER_H))

    tick = cv2.getTickCount()
    inst_fps = cv2.getTickFrequency() / (tick - prev_tick + 1e-9)
    fps_smooth = 0.9*fps_smooth + 0.1*inst_fps if fps_smooth > 0 else inst_fps
    prev_tick = tick

    # ---------------------- DepthAnything ----------------------
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    sample = transform({"image": rgb})
    inp = torch.from_numpy(sample["image"]).unsqueeze(0).to(device)
    if device.type == "cuda":
        inp = inp.half()

    with torch.no_grad():
        depth = depth_model(inp)[0]

    depth_np = depth.float().cpu().numpy().squeeze()

    dn = depth_np - depth_np.min()
    dn = dn / dn.max() if dn.max() > 0 else dn
    depth_vis = (dn * 255).astype(np.uint8)
    depth_vis = cv2.cvtColor(depth_vis, cv2.COLOR_GRAY2BGR)

    # ---------------------- YOLOv8 ----------------------
    dets = yolo(frame_bgr, verbose=False)[0]

    for det in dets.boxes:
        x1, y1, x2, y2 = det.xyxy[0].cpu().numpy()
        cls = int(det.cls[0].cpu().numpy())
        label = yolo.names[cls]
        color = CLASS_COLORS.get(cls, (0,255,0))

        key = make_key(cls, (x1,y1,x2,y2))
        prev_D = prev_depth.get(key, None)

        # TTC
        TTC, newD = compute_ttc(
            depth_np, (x1,y1,x2,y2),
            prev_D,
            fps=fps_smooth if fps_smooth > 1 else 30,
            near_is_larger=DEPTH_NEAR_IS_LARGER
        )
        prev_depth[key] = newD

        # Safe depth rate
        if prev_D is None or newD is None or np.isnan(newD):
            depth_rate = 0.0
        else:
            depth_rate = (newD - prev_D) * fps_smooth

        # ---------------- CSV LOGGING ----------------
        with open(CSV_PATH, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                int(cap.get(cv2.CAP_PROP_POS_FRAMES)),
                cls, label,
                int(x1), int(y1), int(x2), int(y2),
                newD if newD is not None else "None",
                depth_rate,
                "inf" if np.isinf(TTC) else float(TTC)
            ])
        # -------------------------------------------------

        # Drawing
        cv2.rectangle(frame_bgr, (int(x1),int(y1)), (int(x2),int(y2)), color, 2)
        cv2.rectangle(frame_bgr, (int(x1),int(y1)-22), (int(x1)+160,int(y1)), color, -1)

        ttc_text = "inf" if np.isinf(TTC) else f"{TTC:.2f}s"
        cv2.putText(frame_bgr, f"{label} | TTC: {ttc_text}",
                    (int(x1)+5, int(y1)-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,0), 2)

    # HUD FPS
    cv2.putText(frame_bgr, f"FPS: {fps_smooth:.1f}", (8,22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    cv2.imshow("YOLOv8 + TTC", frame_bgr)
    cv2.imshow("DepthAnything Depth", depth_vis)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
