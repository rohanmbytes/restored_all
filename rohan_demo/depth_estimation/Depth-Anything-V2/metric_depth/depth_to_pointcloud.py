import argparse
import cv2
import glob
import numpy as np
import open3d as o3d
import os
from PIL import Image
import torch

from depth_anything_v2.dpt import DepthAnythingV2


def main():
    parser = argparse.ArgumentParser(description='Generate depth maps and point clouds from images.')
    parser.add_argument('--encoder', default='vits', type=str, choices=['vits', 'vitb', 'vitl', 'vitg'])
    parser.add_argument('--load-from', type=str, required=True)
    parser.add_argument('--max-depth', default=20, type=float)
    parser.add_argument('--img-path', type=str, required=True)
    parser.add_argument('--outdir', type=str, default='./vis_pointcloud')
    parser.add_argument('--focal-length-x', default=470.4, type=float)
    parser.add_argument('--focal-length-y', default=470.4, type=float)
    args = parser.parse_args()

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
        'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
    }

    depth_anything = DepthAnythingV2(
        **{**model_configs[args.encoder], 'max_depth': args.max_depth}
    )

    state = torch.load(args.load_from, map_location="cpu")
    depth_anything.load_state_dict(state)
    depth_anything = depth_anything.to(DEVICE).eval()

    if os.path.isfile(args.img_path):
        if args.img_path.endswith('.txt'):
            with open(args.img_path, 'r') as f:
                filenames = f.read().splitlines()
        else:
            filenames = [args.img_path]
    else:
        filenames = glob.glob(os.path.join(args.img_path, '**/*'), recursive=True)

    os.makedirs(args.outdir, exist_ok=True)

    for k, filename in enumerate(filenames):
        print(f'Processing {k+1}/{len(filenames)}: {filename}')

        color_image = Image.open(filename).convert('RGB')
        width, height = color_image.size

        bgr = cv2.imread(filename)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        with torch.no_grad():
            pred = depth_anything.infer_image(rgb, height)

        pred_img = Image.fromarray(pred).resize((width, height), Image.NEAREST)
        z = np.array(pred_img)

        x, y = np.meshgrid(np.arange(width), np.arange(height))
        x = (x - width / 2) / args.focal_length_x
        y = (y - height / 2) / args.focal_length_y

        points = np.stack((x * z, y * z, z), axis=-1).reshape(-1, 3)
        colors = np.array(color_image).reshape(-1, 3) / 255.0

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)

        out_path = os.path.join(
            args.outdir,
            os.path.splitext(os.path.basename(filename))[0] + ".ply"
        )
        o3d.io.write_point_cloud(out_path, pcd)


if __name__ == '__main__':
    main()
