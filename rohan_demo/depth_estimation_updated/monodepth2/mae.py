import os
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

import networks
from layers import disp_to_depth


def load_kitti_depth(path):
    depth = cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32)
    return depth / 256.0


def compute_kitti_metrics(pred_rel, gt):
    if pred_rel.shape != gt.shape:
        gt = cv2.resize(gt, (pred_rel.shape[1], pred_rel.shape[0]), interpolation=cv2.INTER_NEAREST)

    mask = (gt > 0) & (gt < 80)

    if mask.sum() < 20:
        return None

    scale = np.median(gt[mask]) / np.median(pred_rel[mask])
    pred_scaled = pred_rel * scale

    gt_valid = gt[mask]
    pred_valid = pred_scaled[mask]

    abs_rel = np.mean(np.abs(gt_valid - pred_valid) / gt_valid)
    sq_rel = np.mean(((gt_valid - pred_valid)**2) / gt_valid)
    rmse = np.sqrt(np.mean((gt_valid - pred_valid)**2))
    rmse_log = np.sqrt(np.mean((np.log(gt_valid) - np.log(pred_valid))**2))

    thresh = np.maximum(gt_valid / pred_valid, pred_valid / gt_valid)
    d1 = (thresh < 1.25).mean()
    d2 = (thresh < 1.25**2).mean()
    d3 = (thresh < 1.25**3).mean()

    mae = np.mean(np.abs(gt_valid - pred_valid))

    return abs_rel, sq_rel, rmse, rmse_log, d1, d2, d3, mae


def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root = "./tiny_kitti"
    img_dir = os.path.join(root, "image")
    gt_dir = os.path.join(root, "groundtruth_depth")

    model_name = "mono_1024x320"
    model_path = os.path.join("models", model_name)

    encoder_path = os.path.join(model_path, "encoder.pth")
    depth_path = os.path.join(model_path, "depth.pth")

    print("Loading encoder:", encoder_path)
    enc_dict = torch.load(encoder_path, map_location="cpu")

    H = enc_dict["height"]
    W = enc_dict["width"]

    encoder = networks.ResnetEncoder(18, False)
    encoder.load_state_dict({k: v for k, v in enc_dict.items() if k in encoder.state_dict()})
    encoder.to(device).eval()

    print("Loading depth decoder:", depth_path)
    dec_dict = torch.load(depth_path, map_location="cpu")

    decoder = networks.DepthDecoder(encoder.num_ch_enc, scales=range(4))
    decoder.load_state_dict(dec_dict)
    decoder.to(device).eval()

    tfm = transforms.ToTensor()

    ABSREL = []
    SQREL = []
    RMSE = []
    RMSELOG = []
    D1 = []
    D2 = []
    D3 = []
    MAE = []

    for fname in sorted(os.listdir(img_dir)):
        if not fname.endswith(".png"):
            continue

        img_path = os.path.join(img_dir, fname)

        # FIXED: correct GT filename rule
        gt_name = fname.replace("_sync_image_", "_sync_groundtruth_depth_", 1)
        gt_path = os.path.join(gt_dir, gt_name)

        if not os.path.exists(gt_path):
            print("Missing GT:", gt_name)
            continue

        img = Image.open(img_path).convert("RGB")
        img_resized = img.resize((W, H), Image.LANCZOS)
        img_tensor = tfm(img_resized).unsqueeze(0).to(device)

        with torch.no_grad():
            feats = encoder(img_tensor)
            out = decoder(feats)
            disp = out[("disp", 0)]
            _, pred_rel = disp_to_depth(disp, 0.1, 100)
            pred_rel = pred_rel.squeeze().cpu().numpy()

        gt = load_kitti_depth(gt_path)

        metrics = compute_kitti_metrics(pred_rel, gt)
        if metrics is None:
            continue

        absrel, sqrel, rmse, rmse_log, d1, d2, d3, mae = metrics

        print(f"{fname}  AbsRel={absrel:.4f}  RMSE={rmse:.3f}  MAE={mae:.3f}")

        ABSREL.append(absrel)
        SQREL.append(sqrel)
        RMSE.append(rmse)
        RMSELOG.append(rmse_log)
        D1.append(d1)
        D2.append(d2)
        D3.append(d3)
        MAE.append(mae)

    print("\n================ KITTI RESULTS ================")
    print(f"AbsRel:   {np.mean(ABSREL):.4f}")
    print(f"SqRel:    {np.mean(SQREL):.4f}")
    print(f"RMSE:     {np.mean(RMSE):.4f}")
    print(f"RMSE_log: {np.mean(RMSELOG):.4f}")
    print(f"δ < 1.25:   {np.mean(D1):.4f}")
    print(f"δ < 1.25²:  {np.mean(D2):.4f}")
    print(f"δ < 1.25³:  {np.mean(D3):.4f}")
    print(f"MAE:      {np.mean(MAE):.4f}")
    print("===============================================")


if __name__ == "__main__":
    main()
