import cv2
import torch
import numpy as np
from torchvision import transforms
import networks
from layers import disp_to_depth
import time

# =========================
# TTC (Method 2: Stabilized)
# =========================
def ema(prev, new, alpha):
    if prev is None:
        return new.copy()
    return alpha * new + (1.0 - alpha) * prev

def compute_ttc_stabilized(prev_z, z, dt, ttc_cap=20.0):
    if prev_z is None or dt <= 0:
        return np.full_like(z, np.inf, dtype=np.float32)
    dz = (z - prev_z) / max(dt, 1e-6)
    approaching = dz < 0.0
    denom = -dz
    denom[~approaching] = np.nan
    denom = np.maximum(denom, 1e-6)
    ttc = np.full_like(z, np.inf, dtype=np.float32)
    ttc_val = z / denom
    ttc[approaching] = np.clip(ttc_val, 0.0, ttc_cap)[approaching]
    return ttc

def make_ttc_visual(base_w, base_h, ttc_map, roi=(0.25, 0.85, 0.35, 0.65)):
    H, W = ttc_map.shape
    finite = np.isfinite(ttc_map)
    max_finite = np.nanmax(np.where(finite, ttc_map, 0.0))
    max_finite = max(max_finite, 1e-3)
    ttc_norm = np.ones_like(ttc_map, dtype=np.float32)
    ttc_norm[finite] = np.clip(ttc_map[finite] / max_finite, 0.0, 1.0)
    ttc_u8 = (ttc_norm * 255).astype(np.uint8)
    vis = cv2.applyColorMap(ttc_u8, cv2.COLORMAP_INFERNO)

    y0 = int(roi[0] * H); y1 = int(roi[1] * H)
    x0 = int(roi[2] * W); x1 = int(roi[3] * W)
    cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 255, 255), 1)

    if (W, H) != (base_w, base_h):
        vis = cv2.resize(vis, (base_w, base_h), interpolation=cv2.INTER_NEAREST)
    return vis

def min_ttc_in_roi(ttc_map, roi=(0.25, 0.85, 0.35, 0.65)):
    H, W = ttc_map.shape
    y0 = int(roi[0] * H); y1 = int(roi[1] * H)
    x0 = int(roi[2] * W); x1 = int(roi[3] * W)
    roi_ttc = ttc_map[y0:y1, x0:x1]
    finite = roi_ttc[np.isfinite(roi_ttc)]
    return float(np.min(finite)) if finite.size else float("inf")

# ======================================
#  MONODEPTH2 MAIN (FIXED VERSION)
# ======================================
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_path", type=str, required=True)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--roi", type=float, nargs=4, default=[0.25, 0.85, 0.35, 0.65])
    parser.add_argument("--ema_alpha", type=float, default=0.2)  # Reduced smoothing
    parser.add_argument("--alert_ttc", type=float, default=2.0)
    parser.add_argument("--debug", action="store_true", help="Show debug info")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using:", device)

    # Load model ----------------------------------------------------
    model_path = f"models/{args.model_name}"
    encoder_path = f"{model_path}/encoder.pth"
    depth_path = f"{model_path}/depth.pth"

    encoder = networks.ResnetEncoder(18, False)
    loaded_dict_enc = torch.load(encoder_path, map_location=device)
    feed_h = loaded_dict_enc["height"]
    feed_w = loaded_dict_enc["width"]
    encoder.load_state_dict({k: v for k, v in loaded_dict_enc.items() if k in encoder.state_dict()})
    encoder.to(device).eval()

    depth_decoder = networks.DepthDecoder(num_ch_enc=encoder.num_ch_enc, scales=range(4))
    depth_decoder.load_state_dict(torch.load(depth_path, map_location=device))
    depth_decoder.to(device).eval()

    # Video ---------------------------------------------------------
    cap = cv2.VideoCapture(args.video_path)
    to_tensor = transforms.ToTensor()

    prev_time = time.time()
    fps_ema = 0
    frame_times = []

    print("Running... (Press 'q' to quit, 'd' to toggle debug)")

    # TTC state -----------------------------------------------------
    prev_z = None
    ema_state = None
    
    # Global depth bounds for consistent normalization
    GLOBAL_MIN_DEPTH = 0.1
    GLOBAL_MAX_DEPTH = 100.0
    
    show_debug = args.debug

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        H, W, _ = frame.shape

        # Preprocess
        resized = cv2.resize(frame, (feed_w, feed_h))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        inp = to_tensor(rgb).unsqueeze(0).to(device)

        # Predict disparity
        with torch.no_grad():
            feats = encoder(inp)
            outputs = depth_decoder(feats)
            disp = outputs[("disp", 0)].cpu()

        disp_resized = torch.nn.functional.interpolate(
            disp, size=(H, W), mode="bilinear", align_corners=False
        ).squeeze().numpy()

        # ✅ Convert disparity → depth (metric depth in meters)
        scaled_disp, depth = disp_to_depth(
            torch.tensor(disp_resized).unsqueeze(0).unsqueeze(0),
            GLOBAL_MIN_DEPTH, GLOBAL_MAX_DEPTH
        )
        depth = depth.squeeze().numpy()

        # ✅ Use CONSISTENT normalization across all frames
        depth01 = np.clip((depth - GLOBAL_MIN_DEPTH) / (GLOBAL_MAX_DEPTH - GLOBAL_MIN_DEPTH), 0, 1)

        # ✅ Apply light EMA smoothing only
        ema_state = ema(ema_state, depth01, args.ema_alpha)
        z_use = ema_state

        # ✅ Calculate dt
        now = time.time()
        dt = now - prev_time
        prev_time = now

        # ✅ Compute TTC map
        ttc_map = compute_ttc_stabilized(prev_z, z_use, dt)
        
        # Debug output
        if show_debug and prev_z is not None:
            dz = (z_use - prev_z) / max(dt, 1e-6)
            approaching_pct = (dz < 0).mean() * 100
            print(f"Depth: [{depth.min():.2f}, {depth.max():.2f}]m | "
                  f"dz: [{dz.min():.4f}, {dz.max():.4f}] | "
                  f"Approaching: {approaching_pct:.1f}%")
        
        prev_z = z_use.copy()

        # ✅ Create visualizations
        ttc_vis = make_ttc_visual(W, H, ttc_map, roi=tuple(args.roi))

        # Optional: Show depth map for debugging
        if show_debug:
            depth_vis = cv2.applyColorMap((depth01 * 255).astype(np.uint8), cv2.COLORMAP_JET)
            y0 = int(args.roi[0] * H); y1 = int(args.roi[1] * H)
            x0 = int(args.roi[2] * W); x1 = int(args.roi[3] * W)
            cv2.rectangle(depth_vis, (x0, y0), (x1, y1), (255, 255, 255), 1)
            cv2.imshow("Depth Map", depth_vis)

        # ✅ Calculate FPS
        instant_fps = 1.0 / dt if dt > 0 else 0
        fps_ema = fps_ema * 0.8 + instant_fps * 0.2
        frame_times.append(dt)
        if len(frame_times) > 60:
            frame_times.pop(0)

        # ✅ Get minimum TTC in ROI
        min_ttc = min_ttc_in_roi(ttc_map, roi=tuple(args.roi))
        color = (0, 255, 0) if min_ttc > args.alert_ttc else (0, 0, 255)

        # Display info
        cv2.putText(ttc_vis, f"Min TTC(ROI): {min_ttc:.2f}s", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        cv2.putText(ttc_vis, f"FPS: {fps_ema:.1f}", (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        
        if show_debug:
            cv2.putText(ttc_vis, "DEBUG MODE", (20, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow("Monodepth2 TTC", ttc_vis)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('d'):
            show_debug = not show_debug
            if not show_debug:
                cv2.destroyWindow("Depth Map")

    cap.release()
    cv2.destroyAllWindows()
    print("Done.")

if __name__ == "__main__":
    main()