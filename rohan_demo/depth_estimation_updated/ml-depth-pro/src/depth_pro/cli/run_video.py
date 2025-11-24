#!/usr/bin/env python3
"""
DepthPro Video Inference Script
CLI-friendly version following Apple's run.py style.
"""

import argparse
import logging
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from matplotlib import pyplot as plt

# Add src to Python path
import sys
sys.path.append(str(Path(__file__).parent / "src"))

from depth_pro import create_model_and_transforms


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def plt_colormap(arr):
    cmap = plt.get_cmap("turbo")
    return cmap(arr)[..., :3]


def run_video(args):
    device = get_device()

    logging.info(f"Using device: {device}")
    model, transform = create_model_and_transforms(
        device=device,
        precision=torch.half,
    )
    model.eval()

    cap = cv2.VideoCapture(str(args.video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video_path}")

    if args.output_path:
        args.output_path.mkdir(parents=True, exist_ok=True)
        out_path = str(args.output_path / "depth_video_output.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = cap.get(cv2.CAP_PROP_FPS)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    else:
        writer = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.time()

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inp = transform(rgb).to(device)

        with torch.no_grad():
            pred = model.infer(inp)

        depth = pred["depth"].detach().cpu().numpy().squeeze()
        inv = 1.0 / depth

        max_v = min(inv.max(), 1 / 0.1)
        min_v = max(inv.min(), 1 / 250)
        inv_n = (inv - min_v) / (max_v - min_v)

        vis = (plt_colormap(inv_n) * 255).astype(np.uint8)
        vis = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)

        fps_text = 1.0 / (time.time() - t0)
        cv2.putText(vis, f"FPS: {fps_text:.2f}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

        if not args.skip_display:
            cv2.imshow("DepthPro Video", vis)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        if writer:
            writer.write(vis)

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    logging.info("Video processing completed.")


def main():
    parser = argparse.ArgumentParser(description="DepthPro video inference script")

    parser.add_argument(
        "-i", "--video-path",
        type=Path,
        required=True,
        help="Path to input video"
    )

    parser.add_argument(
        "-o", "--output-path",
        type=Path,
        help="Directory to save output video"
    )

    parser.add_argument(
        "--skip-display",
        action="store_true",
        help="Skip window display (useful for servers)"
    )

    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logs"
    )

    args = parser.parse_args()

    if args.verbose:
        logging.basicConfig(level=logging.INFO)

    run_video(args)


if __name__ == "__main__":
    main()
