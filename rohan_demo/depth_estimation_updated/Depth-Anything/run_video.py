import argparse
import cv2
import numpy as np
import os
import torch
import torch.nn.functional as F
import time
from torchvision.transforms import Compose

from depth_anything.dpt import DepthAnything
from depth_anything.util.transform import Resize, NormalizeImage, PrepareForNet


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-path", type=str)
    parser.add_argument("--encoder", type=str, default="vits", choices=["vits", "vitb", "vitl"])
    args = parser.parse_args()

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    depth_anything = DepthAnything.from_pretrained(
        f"LiheYoung/depth_anything_{args.encoder}14"
    ).to(DEVICE).eval()

    transform = Compose([
        Resize(
            width=384,         # SPEED OPTIMIZATION (was 518)
            height=384,
            resize_target=False,
            keep_aspect_ratio=True,
            ensure_multiple_of=14,
            resize_method="lower_bound",
            image_interpolation_method=cv2.INTER_AREA,   # faster than cubic
        ),
        NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        PrepareForNet(),
    ])

    cap = cv2.VideoCapture(args.video_path)

    if not cap.isOpened():
        print("Could not open video")
        exit()

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    prev_time = time.time()

    while True:
        ret, raw_frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB) / 255.0
        frame = transform({"image": frame_rgb})["image"]
        frame = torch.from_numpy(frame).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            depth = depth_anything(frame)

        depth = F.interpolate(
            depth[None],
            (frame_height, frame_width),
            mode="bilinear",
            align_corners=False
        )[0, 0]

        depth = (depth - depth.min()) / (depth.max() - depth.min()) * 255.0
        depth_uint8 = depth.cpu().numpy().astype(np.uint8)

        depth_gray_3c = cv2.cvtColor(depth_uint8, cv2.COLOR_GRAY2BGR)

        combined = cv2.hconcat([raw_frame, depth_gray_3c])

        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time)
        prev_time = curr_time

        cv2.putText(
            combined,
            f"FPS: {fps:.1f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

        cv2.imshow("DepthAnything Popup (Optimized)", combined)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
