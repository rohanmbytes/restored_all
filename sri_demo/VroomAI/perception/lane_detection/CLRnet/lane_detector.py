import numpy as np
import torch
import cv2
import os
import time
import os.path as osp
from clrnet.datasets.process import Process
from clrnet.models.registry import build_net
from clrnet.utils.config import Config
from clrnet.utils.visualization import imshow_lanes
from clrnet.utils.net_utils import load_network


class LaneDetector:
    def __init__(self, config_path, model_path, show=False, save_dir=None, save_only=False):
        """Initialize the lane detection model."""
        self.cfg = Config.fromfile(config_path)
        self.cfg.show = show
        self.cfg.savedir = save_dir
        self.cfg.load_from = model_path
        self.cfg.save_only = save_only
        device = torch.device("cuda:0")  # Change to "cuda:1" if needed
        torch.cuda.set_device(device)
        self.processes = Process(self.cfg.val_process, self.cfg)
        self.net = build_net(self.cfg)
        self.net = torch.nn.DataParallel(self.net).cuda()
        self.net.eval()
        load_network(self.net, self.cfg.load_from)

        if self.cfg.savedir and not osp.exists(self.cfg.savedir):
            os.makedirs(self.cfg.savedir)

    def preprocess(self, img):
        """Preprocess a single image for lane detection."""
        if isinstance(img, str):
            img = cv2.imread(img)
        
        if img is None:
            raise ValueError("Invalid image provided for preprocessing.")

        img = cv2.resize(img, (1640, 590), interpolation=cv2.INTER_CUBIC)
        img_data = img[self.cfg.cut_height:, :, :].astype(np.float32)

        data = {'img': img_data, 'lanes': []}
        data = self.processes(data)
        data['img'] = data['img'].unsqueeze(0)
        data.update({'ori_img': img})
        return data

    def inference(self, img):
        """Run inference on a single image."""
        data = self.preprocess(img)
        t1 = time.time()
        with torch.no_grad():
            data = self.net(data)
            data = self.net.module.get_lanes(data)
        print("fps :", 1/(time.time()-t1))
        
        return data

    def save_result(self, data, output_path=None):
        """Save inference results."""
        lanes = [lane.to_array(self.cfg) for lane in data['lanes']]
        if self.cfg.savedir and output_path:
            output_file = osp.join(self.cfg.savedir, output_path)
        else:
            output_file = osp.join(self.cfg.savedir, "lane_result.jpg")

        
