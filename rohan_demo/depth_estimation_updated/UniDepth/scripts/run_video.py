import argparse
import cv2
import torch
import numpy as np
from unidepth.utils import colorize
from unidepth.utils.camera import Pinhole
import time


def load_model(model_name, device):
    print(f"Loading UniDepth using TorchHub… ({model_name})")

    # Extract backbone from "--model unidepth-v2-vits"
    backbone = model_name.split("-")[-1]

    version = "v2"

    model = torch.hub.load(
        "lpiccinelli-eth/UniDepth",
        "UniDepth",
        version=version,
        backbone=backbone,
        pretrained=True,
        trust_repo=True,
        force_reload=False
    )

    model = model.to(device).eval()
    print("Model loaded.")
    return model


def run_video(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    model = load_model(args.model, device)

    cap = cv2.VideoCapture(str(args.input))

    if not cap.isOpened():
        print("Failed to open video.")
        return

    # Fake intrinsics – UniDepth can infer depth scale without K
    K = torch.eye(3).unsqueeze(0)
    camera = Pinhole(K=K).to(device)

    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_torch = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0).to(device)

        with torch.inference_mode():
            preds = model.infer(rgb_torch, camera)

        depth = preds["depth"].squeeze().detach().cpu().numpy()
        depth_vis = colorize(depth, vmin=0.1, vmax=10.0)

        fps = 1.0 / (time.time() - prev_time)
        prev_time = time.time()

        cv2.putText(depth_vis, f"{fps:.2f} FPS", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow("UniDepth V2 – Depth", depth_vis)
        cv2.imshow("Input", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Run UniDepth V2 on video.")
    parser.add_argument("-i", "--input", required=True, help="Path to input video")
    parser.add_argument("--model", default="unidepth-v2-vits",
                        help="Model name: unidepth-v2-vits / unidepth-v2-vitb14 / unidepth-v2-vitl14")

    args = parser.parse_args()
    run_video(args)


if __name__ == "__main__":
    main()
