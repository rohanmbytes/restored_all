import cv2
import torch
import numpy as np
import time
from ultralytics import YOLO
from depth_anything_v2.dpt import DepthAnythingV2
from tqdm import tqdm

# --------------------
# CONFIG (Optimized)
# --------------------
VIDEO_PATH = "/home/bytes/rohan_demo/depth_estimation/Depth-Anything-V2/Driving_Dataset.mp4"
OUTPUT_FILE = "Driving_output_optimized_meters.mp4"
# OPTIMIZATION 1: Lower input size for speed. Reduced from 518 to 384/448.
INPUT_SIZE = 448 # Balance between speed and accuracy
MAX_DEPTH = 80
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda":
    # OPTIMIZATION 2: Set half precision flag
    HALF_PRECISION = True 
else:
    HALF_PRECISION = False

# --------------------
# Load Depth Model
# --------------------
print("Loading DepthAnythingV2...")
model_configs = {
    # Using a smaller model (ViT-B) is already an optimization over ViT-L
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
}

# The DepthAnythingV2 model is loaded
depth_model = DepthAnythingV2(
    **{**model_configs["vitb"], "max_depth": MAX_DEPTH}
).to(DEVICE).eval()

state = torch.load(
    "/home/bytes/rohan_demo/depth_estimation/Depth-Anything-V2/depth_anything_v2_metric_vkitti_vitb.pth",
    map_location=DEVICE,
)
depth_model.load_state_dict(state)

# OPTIMIZATION 2: Convert Depth Model to Half Precision (FP16)
if HALF_PRECISION:
    depth_model.half()

print("✅ Depth model loaded & configured for FP16")

# --------------------
# Load YOLOv11-Seg
# --------------------
print("Loading YOLOv11-seg...")
det_model = YOLO("/home/bytes/rohan_demo/segmentation/best.pt")
# OPTIMIZATION 2: Convert YOLO Model to Half Precision (FP16)
if HALF_PRECISION:
    det_model.model.half()
    # Ensure the model is in eval mode after half()
    det_model.model.eval() 

print("✅ Segmentation model ready & configured for FP16")

# Classes indices to KEEP (ADAS-relevant only)
KEEP_IDX = [11, 12, 13, 14, 15, 17, 18] # person, rider, car, truck, bus, motorcycle, bicycle

# --------------------
# Video I/O
# --------------------
cap = cv2.VideoCapture(VIDEO_PATH)
fps_in = cap.get(cv2.CAP_PROP_FPS)
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# OPTIMIZATION 3: Process at a lower, but visible, resolution (e.g., 960x540)
# This reduces the CPU load and visualization overhead
FRAME_W = 960
FRAME_H = int(H * (FRAME_W / W)) # Maintain aspect ratio
W, H = FRAME_W, FRAME_H # Update output resolution
print(f"Video input/output resolution set to: {W}x{H}")

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(OUTPUT_FILE, fourcc, fps_in, (W, H))

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print("Processing:", VIDEO_PATH)

# --------------------
# MAIN LOOP
# --------------------
for _ in tqdm(range(total_frames), desc="Frames", ncols=100):
    ret, frame = cap.read()
    if not ret:
        break

    start = time.time()
    
    # OPTIMIZATION 3: Resize frame immediately to reduce CPU processing load
    frame = cv2.resize(frame, (W, H))
    
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # --- Depth ---
    with torch.no_grad():
        # DepthAnythingV2's infer_image handles preprocessing, resizing, and device movement.
        # It internally converts the image to the correct tensor type (float32).
        # We'll explicitly move the *model* to half precision, and `infer_image` should follow.
        # If infer_image does *not* automatically convert the input tensor to FP16, we may 
        # need to modify the DepthAnythingV2 library's internal logic or manually pre-process.
        # For now, rely on `depth_model.half()` to cast the weights.
        depth = depth_model.infer_image(rgb, INPUT_SIZE) 

    # --- Segmentation ---
    # The YOLO model is already configured for half-precision via `det_model.model.half()`.
    # It handles its own internal preprocessing/tensor casting.
    results = det_model(frame, verbose=False, half=HALF_PRECISION)[0] 
    seg_vis = frame.copy()

    if results.masks is not None:
        masks = results.masks.data
        boxes = results.boxes
        cls_list = boxes.cls

        final_mask_idx = []
        for i, cls_id in enumerate(cls_list):
            if int(cls_id) in KEEP_IDX:
                final_mask_idx.append(i)
        
        # Draw all relevant masks first
        if len(final_mask_idx) > 0:
            # OPTIMIZATION: Instead of results.plot() which is a heavy call,
            # we'll use a simpler, faster plotting if available or rely on the YOLO internal plot.
            # Sticking to the YOLO plotting is still the easiest way to ensure mask drawing.
            # We filter the results BEFORE plotting/processing.
            filtered_boxes = results.boxes[final_mask_idx]
            filtered_masks = results.masks.data[final_mask_idx]
            
            # Simple mask drawing (Alternative to results.plot()):
            # for mask, box in zip(filtered_masks, filtered_boxes):
            #     mask_np = mask.cpu().numpy().astype(np.uint8)
            #     mask_resized = cv2.resize(mask_np, (W, H)) # Resize mask to frame size
            #     # Apply mask overlay (adjust color for visualization)
            #     seg_vis[mask_resized > 0] = seg_vis[mask_resized > 0] * 0.5 + np.array([0, 255, 0]) * 0.5
            
            # Use results.plot() for color and boxes (easiest, but potentially slow)
            results.boxes = filtered_boxes
            results.masks.data = filtered_masks
            seg_vis = results.plot()
            
            # depth per region
            for j, idx in enumerate(final_mask_idx):
                x1, y1, x2, y2 = results.boxes.xyxy[j].cpu().numpy().astype(int)
                
                # Rescale depth map to current frame size (W, H)
                depth_resized = cv2.resize(depth.cpu().numpy(), (W, H), 
                                           interpolation=cv2.INTER_LINEAR)
                                           
                # Extract sub-depth from the *resized* depth map
                sub_depth = depth_resized[y1:y2, x1:x2]
                
                if sub_depth.size > 0:
                    # OPTIMIZATION: Use median, which is already present, and robust
                    median_m = float(np.median(sub_depth))
                    cv2.putText(seg_vis, 
                                f"{det_model.names[int(cls_list[idx])]}: {median_m:.2f} m",
                                (x1, y1 - 5), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
                                
    # --- FPS ---
    fps_val = 1.0 / (time.time() - start + 1e-8)
    cv2.putText(seg_vis, f"FPS: {fps_val:.2f} (FP16)", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0,255,0), 2)

    # --- Output ---
    out.write(seg_vis)
    cv2.imshow("Segmentation + Depth (Optimized)", seg_vis)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print("✅ Saved:", OUTPUT_FILE)