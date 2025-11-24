import sys
import os
import time
import cv2
import numpy as np
import torch
import warnings

# --- 1. BYPASS BROKEN IMPORTS ---
# We define the model loading here so we don't rely on 'ttc_camera.py'
from depth_anything_v2.dpt import DepthAnythingV2
from ultralytics import YOLO

warnings.filterwarnings("ignore")

# --- 2. CONFIGURATION (CORRECT PATHS) ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Updated paths for user 'prakhar'
DEPTH_WEIGHTS = "/home/prakhar/restored_all/rohan_demo/depth_estimation/Depth-Anything-V2/depth_anything_v2_metric_vkitti_vits.pth"
# We use the .pt model to guarantee it runs without TensorRT errors first
YOLO_MODEL_PATH = "yolov8s.pt" 

def main():
    print(f"✅ Starting on {DEVICE}...")

    # --- 3. LOAD DEPTH MODEL ---
    print(f"⏳ Loading Depth Model from: {DEPTH_WEIGHTS}")
    if not os.path.exists(DEPTH_WEIGHTS):
        print(f"❌ ERROR: File not found: {DEPTH_WEIGHTS}")
        sys.exit(1)

    try:
        model_cfg = {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]}
        depth_model = DepthAnythingV2(**model_cfg, max_depth=20.0)
        depth_model.load_state_dict(torch.load(DEPTH_WEIGHTS, map_location=DEVICE))
        depth_model = depth_model.to(DEVICE).eval()
        if DEVICE == "cuda": depth_model.half()
        print("✅ Depth Model Loaded Successfully!")
    except Exception as e:
        print(f"❌ Error loading depth model: {e}")
        sys.exit(1)

    # --- 4. LOAD YOLO MODEL ---
    print(f"⏳ Loading YOLO Model: {YOLO_MODEL_PATH}")
    try:
        yolo_model = YOLO(YOLO_MODEL_PATH)
        print("✅ YOLO Model Loaded Successfully!")
    except Exception as e:
        print(f"❌ Error loading YOLO: {e}")
        sys.exit(1)

    print("\n🎉 SUCCESS: All models loaded. Your environment is healthy.")
    print("Next Step: You can now copy the logic from 'working_demo.py' provided earlier.")

if __name__ == "__main__":
    main()