import os
import cv2
import numpy as np
import torch
from torchvision.transforms import Compose
from depth_anything.dpt import DepthAnything
from depth_anything.util.transform import Resize, NormalizeImage, PrepareForNet

# ============================================================
# Paths
# ============================================================
TINY_KITTI_ROOT = "./tiny_kitti"
IMG_DIR = os.path.join(TINY_KITTI_ROOT, "image")
GT_DIR = os.path.join(TINY_KITTI_ROOT, "groundtruth_depth")

# ============================================================
# Load DepthAnything V1
# ============================================================
encoder = "vits"
model_configs = {
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vits": {"encoder": "vits", "features": 64,  "out_channels": [48, 96, 192, 384]},
}

model = DepthAnything(model_configs[encoder])
ckpt = torch.load("depth_anything_vits14.pth", map_location="cuda")
model.load_state_dict(ckpt)
model = model.cuda().eval().half()

# ============================================================
# Preprocessing
# ============================================================
transform = Compose([
    Resize(
        width=320, height=320,
        resize_target=False,
        keep_aspect_ratio=True,
        ensure_multiple_of=14,
        resize_method='lower_bound',
        image_interpolation_method=cv2.INTER_CUBIC
    ),
    NormalizeImage(mean=[0.485, 0.456, 0.406],
                   std=[0.229, 0.224, 0.225]),
    PrepareForNet(),
])

# ============================================================
# Utility: Predict Depth
# ============================================================
def predict_depth(frame):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    sample = transform({"image": frame_rgb})
    image = torch.from_numpy(sample["image"]).unsqueeze(0).cuda().half()

    with torch.no_grad():
        depth = model(image)[0]

    depth_np = depth.float().cpu().numpy()
    depth_norm = (depth_np - depth_np.min()) / (depth_np.max() - depth_np.min() + 1e-9)
    return depth_norm  # 0..1

# ============================================================
# KITTI GT loader (16-bit PNG)
# ============================================================
def load_kitti_gt(path):
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32)
    depth_meters = raw / 256.0
    return depth_meters

# ============================================================
# MAE and RMSE
# ============================================================
def compute_metrics(pred, gt):
    valid = gt > 0  # KITTI uses 0 for invalid pixels
    if valid.sum() == 0:
        return None, None, None

    pred_valid = pred[valid]
    gt_valid = gt[valid]

    mae = np.mean(np.abs(pred_valid - gt_valid))
    rmse = np.sqrt(np.mean((pred_valid - gt_valid)**2))
    log10 = np.mean(np.abs(np.log10(pred_valid + 1e-6) - np.log10(gt_valid + 1e-6)))

    return mae, rmse, log10

# ============================================================
# Evaluation Loop
# ============================================================
image_files = sorted([f for f in os.listdir(IMG_DIR) if f.endswith(".png")])

all_mae, all_rmse, all_log10 = [], [], []

for name in image_files:
    rgb_path = os.path.join(IMG_DIR, name)
    gt_name = name.replace("sync_image_", "sync_groundtruth_depth_")
    gt_path = os.path.join(GT_DIR, gt_name)

    frame = cv2.imread(rgb_path)
    pred = predict_depth(frame)

    gt = load_kitti_gt(gt_path)

    # Resize pred to GT shape
    pred_resized = cv2.resize(pred, (gt.shape[1], gt.shape[0]))

    mae, rmse, log10 = compute_metrics(pred_resized, gt)

    all_mae.append(mae)
    all_rmse.append(rmse)
    all_log10.append(log10)

    print(f"{name} | MAE={mae:.4f}  RMSE={rmse:.4f}  log10={log10:.4f}")

print("\n=== Final Averages ===")
print(f"Mean MAE  : {np.mean(all_mae):.4f}")
print(f"Mean RMSE : {np.mean(all_rmse):.4f}")
print(f"Mean log10: {np.mean(all_log10):.4f}")
