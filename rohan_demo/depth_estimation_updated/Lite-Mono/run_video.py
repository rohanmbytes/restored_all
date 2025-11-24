from __future__ import absolute_import, division, print_function

import os
import time
import argparse
import cv2
import numpy as np
import torch
import torch.nn.functional as F

import networks

def parse_args():
    p = argparse.ArgumentParser(description="Lite-Mono video inference (Jetson-optimized)")
    p.add_argument("--video_path", type=str, required=True, help="input video path")
    p.add_argument("--load_weights_folder", type=str, required=True,
                   help="folder with encoder/depth weights")
    p.add_argument("--model", type=str, default="lite-mono-tiny",
                   choices=["lite-mono", "lite-mono-small", "lite-mono-tiny", "lite-mono-8m"])
    p.add_argument("--no_cuda", action="store_true", help="force CPU")
    p.add_argument("--no_display", action="store_true", help="disable GUI display window")
    p.add_argument("--no_write", action="store_true", help="do not save output video")
    p.add_argument("--gstreamer", action="store_true",
                   help="use Jetson HW H.264 via GStreamer (requires OpenCV with GStreamer)")
    p.add_argument("--out", type=str, default="lite_mono_output.mp4", help="output video path")
    p.add_argument("--use_fp16", action="store_true", help="use FP16 inference on CUDA")
    p.add_argument("--autocast", action="store_true",
                   help="use torch.cuda.amp.autocast (recommended with --use_fp16)")
    p.add_argument("--target_width", type=int, default=None, help="override encoder feed width")
    p.add_argument("--target_height", type=int, default=None, help="override encoder feed height")
    p.add_argument("--side_by_side", action="store_true", help="write/display original | depth")
    p.add_argument("--print_every", type=int, default=60, help="print FPS every N frames")
    return p.parse_args()


def make_writer(path, w, h, fps, use_gst=False):
    if use_gst:
        pipeline = (
            f"appsrc ! videoconvert ! video/x-raw,format=BGRx,width={w},height={h},framerate={int(round(fps))}/1 ! "
            f"nvvidconv ! nvv4l2h264enc insert-sps-pps=true maxperf-enable=1 "
            f"! h264parse ! qtmux ! filesink location={path} sync=false"
        )
        writer = cv2.VideoWriter(pipeline, cv2.CAP_GSTREAMER, 0, fps, (w, h))
        if writer.isOpened():
            return writer
        print("GStreamer writer failed. Falling back to mp4v.")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(path, fourcc, fps, (w, h))


def pick_weight_paths(folder, model):
    # Allows keeping multiple weights in one folder.
    # If model-specific files exist, use them. Else, fall back to default names.
    candidates = {
        "lite-mono": ("encoder.pth", "depth.pth"),
        "lite-mono-small": ("encoder_small.pth", "depth_small.pth"),
        "lite-mono-tiny": ("encoder_tiny.pth", "depth_tiny.pth"),
        "lite-mono-8m": ("encoder.pth", "depth.pth")
    }
    enc_name, dec_name = candidates.get(model, ("encoder.pth", "depth.pth"))
    enc_path = os.path.join(folder, enc_name)
    dec_path = os.path.join(folder, dec_name)
    # Fallback if the model-specific names don't exist but default do:
    if not os.path.exists(enc_path) and os.path.exists(os.path.join(folder, "encoder.pth")):
        enc_path = os.path.join(folder, "encoder.pth")
    if not os.path.exists(dec_path) and os.path.exists(os.path.join(folder, "depth.pth")):
        dec_path = os.path.join(folder, "depth.pth")
    return enc_path, dec_path


def main(args):
    # Device
    cuda_ok = torch.cuda.is_available() and not args.no_cuda
    device = torch.device("cuda" if cuda_ok else "cpu")
    if cuda_ok:
        torch.backends.cudnn.benchmark = True

    # Weights
    enc_path, dec_path = pick_weight_paths(args.load_weights_folder, args.model)
    if not os.path.exists(enc_path) or not os.path.exists(dec_path):
        raise FileNotFoundError(f"Missing weights. Checked: {enc_path} and {dec_path}")

    print("Loading weights from:", args.load_weights_folder)
    print("Encoder:", os.path.basename(enc_path))
    print("Decoder:", os.path.basename(dec_path))

    encoder_ckpt = torch.load(enc_path, map_location="cpu")
    decoder_ckpt = torch.load(dec_path, map_location="cpu")

    feed_h = int(encoder_ckpt.get("height", 192))
    feed_w = int(encoder_ckpt.get("width", 640))

    # Optional override of model input size
    if args.target_width is not None and args.target_height is not None:
        feed_w = int(args.target_width)
        feed_h = int(args.target_height)

    # Build models
    encoder = networks.LiteMono(model=args.model, height=feed_h, width=feed_w)
    encoder.load_state_dict({k: v for k, v in encoder_ckpt.items() if k in encoder.state_dict()}, strict=False)

    depth_decoder = networks.DepthDecoder(encoder.num_ch_enc, scales=range(3))
    depth_decoder.load_state_dict({k: v for k, v in decoder_ckpt.items() if k in depth_decoder.state_dict()}, strict=False)

    # Dtypes / device
    use_fp16 = bool(args.use_fp16 and cuda_ok)
    use_autocast = bool(args.autocast and cuda_ok)

    encoder = encoder.to(device)
    depth_decoder = depth_decoder.to(device)
    if use_fp16 and not use_autocast:
        encoder = encoder.half()
        depth_decoder = depth_decoder.half()

    encoder.eval()
    depth_decoder.eval()

    # Video IO
    cap = cv2.VideoCapture(args.video_path)
    if not cap.isOpened():
        print("Could not open video:", args.video_path)
        return

    in_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if args.side_by_side:
        out_w, out_h = W * 2, H
    else:
        out_w, out_h = W, H

    writer = None
    if not args.no_write:
        writer = make_writer(args.out, out_w, out_h, in_fps, use_gst=args.gstreamer)
        if not writer.isOpened():
            print("Failed to open VideoWriter. Disabling save.")
            writer = None

    device_name = ("CUDA: " + torch.cuda.get_device_name(0)) if cuda_ok else "CPU"
    ema_fps = None
    t_prev = time.time()
    frame_idx = 0

    print("Model:", args.model,
          "| Input size:", f"{feed_w}x{feed_h}",
          "| Device:", device_name,
          "| FP16:", use_fp16,
          "| autocast:", use_autocast)
    print("Processing... Press 'q' to quit.")

    with torch.inference_mode():
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_idx += 1

            # Resize on CPU
            resized_bgr = cv2.resize(frame_bgr, (feed_w, feed_h), interpolation=cv2.INTER_AREA)
            # BGR->RGB float32/float16 [0,1]
            rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
            inp = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).contiguous()  # 1x3xH xW
            inp = inp.to(device, non_blocking=True)
            if use_fp16 and not use_autocast:
                inp = inp.half()
            else:
                inp = inp.float()
            inp = inp / 255.0

            # Inference
            if use_autocast:
                with torch.cuda.amp.autocast():
                    feats = encoder(inp)
                    out = depth_decoder(feats)
            else:
                feats = encoder(inp)
                out = depth_decoder(feats)

            disp = out[("disp", 0)]  # 1x1xhxw
            disp_up = F.interpolate(disp, size=(H, W), mode="bilinear", align_corners=False)  # 1x1xHxW

            d = disp_up.squeeze(0).squeeze(0)
            # Robust contrast stretch on GPU
            p2 = torch.quantile(d, 0.02)
            p98 = torch.quantile(d, 0.98)
            d_norm = (d - p2) / (p98 - p2 + 1e-8)
            d_norm = d_norm.clamp(0, 1)
            d_u8 = (d_norm * 255.0).to(torch.uint8).cpu().numpy()

            # Colormap with OpenCV (fast)
            try:
                depth_color = cv2.applyColorMap(d_u8, cv2.COLORMAP_MAGMA)
            except Exception:
                depth_color = cv2.applyColorMap(d_u8, cv2.COLORMAP_INFERNO)

            # Compose output frame
            if args.side_by_side:
                vis = np.concatenate([frame_bgr, depth_color], axis=1)
            else:
                vis = depth_color

            # FPS
            t_now = time.time()
            inst_fps = 1.0 / max(t_now - t_prev, 1e-6)
            t_prev = t_now
            ema_fps = inst_fps if ema_fps is None else (0.9 * ema_fps + 0.1 * inst_fps)

            # Overlay text
            cv2.putText(vis, f"FPS: {ema_fps:.2f}", (18, 42),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(vis, device_name, (18, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(vis, f"Model: {args.model}  In: {feed_w}x{feed_h}",
                        (18, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

            # Write / display
            if writer is not None and not args.no_write:
                writer.write(vis)
            if not args.no_display:
                cv2.imshow("Lite-Mono Depth (fast)", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if args.print_every > 0 and (frame_idx % args.print_every == 0):
                print(f"[{frame_idx}] FPS: {ema_fps:.2f}")

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    print("Done. Saved to:", args.out if (writer is not None and not args.no_write) else "(not saved)")


if __name__ == "__main__":
    main(parse_args())
