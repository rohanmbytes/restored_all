import cv2
import torch
import numpy as np
from networks.RTMonoDepth.resnet_encoder import ResnetEncoder
from networks.RTMonoDepth.depth_decoder import DepthDecoder
import argparse


def normalize_depth(depth):
    depth_min = depth.min()
    depth_max = depth.max()
    depth_norm = (depth - depth_min) / (depth_max - depth_min + 1e-8)
    return (depth_norm * 255).astype(np.uint8)


def main(video_path, encoder_pth, depth_pth):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    # ----------------------
    # Load encoder
    # ----------------------
    encoder = ResnetEncoder(18, False)
    encoder.load_state_dict(torch.load(encoder_pth, map_location=device))
    encoder.to(device)
    encoder.eval()

    # ----------------------
    # Load depth decoder
    # ----------------------
    depth_decoder = DepthDecoder(num_ch_enc=encoder.num_ch_enc, scales=range(4))
    depth_decoder.load_state_dict(torch.load(depth_pth, map_location=device))
    depth_decoder.to(device)
    depth_decoder.eval()

    # ----------------------
    # Open video
    # ----------------------
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Failed to open video:", video_path)
        return

    input_w, input_h = 640, 192

    print("Running RT-MonoDepth...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Resize to 640x192 as required by RTMD
        img = cv2.resize(frame, (input_w, input_h))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) / 255.0
        tensor = (
            torch.from_numpy(img_rgb)
            .permute(2, 0, 1)
            .float()
            .unsqueeze(0)
            .to(device)
        )

        # Depth inference
        with torch.no_grad():
            features = encoder(tensor)
            outputs = depth_decoder(features)

        disp = outputs[("disp", 0)][0, 0].cpu().numpy()

        # Normalize depth
        depth_vis = normalize_depth(disp)

        # Resize to match original frame
        depth_vis = cv2.resize(depth_vis, (frame.shape[1], frame.shape[0]))
        depth_color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_INFERNO)

        cv2.imshow("RT-MonoDepth Depth", depth_color)
        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
