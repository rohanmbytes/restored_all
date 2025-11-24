import cv2
import torch
import time
import numpy as np
import argparse

from midas.model_loader import load_model
import utils


def create_side_by_side(image, depth, grayscale):
    depth_min = depth.min()
    depth_max = depth.max()

    normalized_depth = 255 * (depth - depth_min) / (depth_max - depth_min + 1e-8)
    normalized_depth *= 3

    right_side = np.repeat(np.expand_dims(normalized_depth, 2), 3, axis=2) / 3
    if not grayscale:
        right_side = cv2.applyColorMap(np.uint8(right_side), cv2.COLORMAP_INFERNO)

    return np.concatenate((image, right_side), axis=1)


def process_frame(device, model, model_type, transform, frame, net_w, net_h, optimize):
    # Convert to RGB float32 [0,1]
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    # Apply MiDaS transform
    data = transform({"image": frame_rgb})
    image = data["image"]

    sample = torch.from_numpy(image).to(device).unsqueeze(0)

    if optimize and device.type == "cuda":
        sample = sample.to(memory_format=torch.channels_last).half()

    with torch.no_grad():
        prediction = model.forward(sample)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=frame.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze().cpu().numpy()

    return prediction


def main(video_path, model_path, model_type, optimize=False, side=False, grayscale=False):
    print("Initialize")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model, transform, net_w, net_h = load_model(
        device, model_path, model_type, optimize, height=None, square=False
    )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Could not open video:", video_path)
        return

    fps_smooth = 0.0
    last_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ************ CRITICAL FIX ************
        # Downscale high-res frames (1080p → 960×540)
        frame = cv2.resize(frame, (960, 540))
        # *************************************

        prediction = process_frame(
            device, model, model_type, transform, frame, net_w, net_h, optimize
        )

        # Visualization output
        if side:
            rgb_vis = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            content = create_side_by_side(rgb_vis, prediction, grayscale)
        else:
            depth_vis = (prediction - prediction.min()) / (prediction.max() - prediction.min() + 1e-8)
            depth_vis = (depth_vis * 255).astype(np.uint8)

            if grayscale:
                content = cv2.cvtColor(depth_vis, cv2.COLOR_GRAY2BGR)
            else:
                content = cv2.applyColorMap(depth_vis, cv2.COLORMAP_INFERNO)

        # FPS overlay
        now = time.time()
        fps = 1.0 / (now - last_time)
        fps_smooth = 0.9 * fps_smooth + 0.1 * fps
        last_time = now

        cv2.putText(
            content,
            f"FPS: {fps_smooth:.2f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
        )

        cv2.imshow("MiDaS Video Depth", content)
        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Finished")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--video", required=True, help="Path to video file")
    parser.add_argument("-m", "--model_weights", required=True)
    parser.add_argument("-t", "--model_type", default="dpt_swin2_tiny_256")
    parser.add_argument("--optimize", action="store_true")
    parser.add_argument("-s", "--side", action="store_true")
    parser.add_argument("--grayscale", action="store_true")

    args = parser.parse_args()

    main(
        args.video,
        args.model_weights,
        args.model_type,
        args.optimize,
        args.side,
        args.grayscale,
    )
