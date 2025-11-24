from ultralytics import YOLO
import cv2
import numpy as np
import torch
import os, sys
import ecal.core.core as ecal_core
from ecal.core.publisher import ProtoPublisher
import pickle
import pathlib as Path
import torch.nn.functional as F

sys.path.append(str(Path.Path(__file__).absolute().parent)+"/")
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

import proto_messages.schemas.proto.data_pb2 as _data

ecal_core.initialize(sys.argv, "mask publisher")
pub_bb = ProtoPublisher("low_points", _data.Data)
pub_lanes = ProtoPublisher("lane_detection", _data.Data)
pub_segmentation = ProtoPublisher("free_space", _data.Data)
pub_depth = ProtoPublisher("depth", _data.Data)
pub_image = ProtoPublisher("image", _data.Data)



model = YOLO("yolo11n-seg.pt")

video_path = "/home/ubuntu/Nehal/VroomAI/VroomAI/perception/testcases/live_accident.mp4"
cap = cv2.VideoCapture(video_path)

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter('output_video.mp4', fourcc, fps, (width, height))

def find_lowest_points_near_line(mask, line_x_func):
    y_coords, x_coords = np.where(mask > 0)
    if len(y_coords) == 0:
        return None, None
    
    left_side_mask = x_coords < line_x_func(y_coords)
    right_side_mask = x_coords >= line_x_func(y_coords)
    
    left_lowest, right_lowest = None, None
    if np.any(left_side_mask):
        left_y = y_coords[left_side_mask]
        left_x = x_coords[left_side_mask]
        left_index = np.lexsort((np.abs(left_x - line_x_func(left_y)), -left_y))
        left_lowest = (left_x[left_index[0]], left_y[left_index[0]])
    if np.any(right_side_mask):
        right_y = y_coords[right_side_mask]
        right_x = x_coords[right_side_mask]
        right_index = np.lexsort((np.abs(right_x - line_x_func(right_y)), -right_y))
        right_lowest = (right_x[right_index[0]], right_y[right_index[0]])
    
    return left_lowest, right_lowest

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    print(frame.shape,"frme shape")
    results = model(frame)
    masks = results[0].masks
    
    if masks is not None:
        mask_tensors = masks.data
        mask_tensors = F.interpolate(mask_tensors.unsqueeze(1), size=(720, 720), mode="nearest").squeeze(1)
        num_masks, h, w = mask_tensors.shape
        print("h and w",h,w)
        mask_image = np.ones((h, w, 3), dtype=np.uint8) * 255
        combined_mask = np.zeros((h, w), dtype=np.uint8)
        
        line_x_func = lambda y: w // 2  # Example: vertical center line
        lowest_points = []
        
        for i in range(num_masks):
            mask_np = mask_tensors[i].cpu().numpy() if isinstance(mask_tensors, torch.Tensor) else mask_tensors[i]
            left, right = find_lowest_points_near_line(mask_np, line_x_func)
            if left is not None:
                lowest_points.append(left)
            if right is not None:
                lowest_points.append(right)
            combined_mask = np.maximum(combined_mask, (mask_np * 255).astype(np.uint8))


        print("sending image")
        img_bytes = pickle.dumps(np.array(frame))
        img_proto = _data.Data()
        img_proto.data = img_bytes
        pub_image.send(img_proto)

        print("lowest points",lowest_points)
        bb_bytes = pickle.dumps(np.array(lowest_points))
        bb_proto = _data.Data()
        bb_proto.data = bb_bytes
        pub_bb.send(bb_proto)
        
        mask_image[combined_mask > 0] = [0, 0, 0]
        for point in lowest_points:
            cv2.circle(mask_image, point, 5, (0, 0, 255), -1)
        
        mask_resized = cv2.resize(mask_image, (width, height))
        out.write(mask_resized)
        cv2.imwrite("masked_image.jpg", mask_resized)
        print("Frame processed and saved.")

cap.release()
out.release()
