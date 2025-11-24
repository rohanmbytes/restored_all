import cv2
import torch
import numpy as np
import os
import argparse
import time
import matplotlib as mpl
import matplotlib.cm as cm

from networks.RTMonoDepth.RTMonoDepth import DepthEncoder, DepthDecoder


def normalize_depth(disp_resized_np):
    vmax = np.percentile(disp_resized_np, 95)
    normalizer = mpl.colors.Normalize(vmin=disp_resized_np.min(), vmax=vmax)
    mapper = cm.ScalarMappable(norm=normalizer, cmap='magma')
    return (mapper.to_rgba(disp_resized_np)[:, :, :3] * 255).astype(np.uint8)


def run_video(video_path, weight_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    encoder_path = os.path.join(weight_path, "encoder.pth")
    depth_decoder_path = os.path.join(weight_path, "depth.pth")

    print("-> Loading encoder:", encoder_path)
    encoder = DepthEncoder()
    loaded_enc = torch.load(encoder_path, map_location=device)

    feed_height = loaded_enc["height"]
    feed_width = loaded_enc["width"]

    filtered = {k: v for k, v in loaded_enc.items() if k in encoder.state_dict()}
    encoder.load_state_dict(filtered)
    encoder.to(device)
    encoder.eval()

    print("-> Loading decoder:", depth_decoder_path)
    decoder = DepthDecoder(num_ch_enc=encoder.num_ch_enc)
    decoder.load_state_dict(torch.load(depth_decoder_path, map_location=device))
    decoder.to(device)
    decoder.eval()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("ERROR: could not open video:", video_path)
        return

    print("-> Running depth on video... Press ESC to quit.")

    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        current_time = time.time()
        fps = 1.0 / (current_time - prev_time)
        prev_time = current_time

        orig_h, orig_w = frame.shape[:2]

        img_resized = cv2.resize(frame, (feed_width, feed_height))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB) / 255.0
        tensor = (
            torch.from_numpy(img_rgb)
            .permute(2, 0, 1)
            .float()
            .unsqueeze(0)
            .to(device)
        )

        with torch.no_grad():
            features = encoder(tensor)
            outputs = decoder(features)

        disp = outputs[("disp", 0)]
        disp_resized = torch.nn.functional.interpolate(
            disp, (orig_h, orig_w), mode="bilinear", align_corners=False
        )

        disp_np = disp_resized.squeeze().cpu().numpy()
        depth_color = normalize_depth(disp_np)

        side = np.concatenate((frame, depth_color), axis=1)

        cv2.putText(
            side,
            f"FPS: {fps:.1f}",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

        cv2.imshow("RT-MonoDepth FULL: RGB | Depth | FPS", side)
        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, required=True, help="Path to input video")
    parser.add_argument("--weights", type=str, required=True, help="Folder with encoder.pth + depth.pth")
    args = parser.parse_args()

    run_video(args.video, args.weights)
