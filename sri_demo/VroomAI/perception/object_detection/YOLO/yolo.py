import numpy as np
import cv2
import torch
import os
import os.path as osp
from ultralytics import YOLO


class YOLOv8Detector:
    def __init__(self, model_path="yolov8n.pt", save_dir=None, show=False):
        """Initialize the YOLOv8 model for object detection."""
        self.model = YOLO(model_path)  # Load YOLOv8 model
        self.show = show
        self.save_dir = save_dir
        self.results = None
        if self.save_dir and not osp.exists(self.save_dir):
            os.makedirs(self.save_dir)

    def preprocess(self, frame):
        """Preprocess a single frame before detection."""
        if isinstance(frame, str):
            frame = cv2.imread(frame)

        if frame is None:
            raise ValueError("Invalid frame provided for preprocessing.")

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # Convert to RGB format for YOLO
        return frame

    def inference(self, frame):
        """Perform object detection on a single frame."""
        frame = self.preprocess(frame)
        results = self.model.track(frame, persist=True, classes=[2, 3, 5, 7], tracker="bytetrack.yaml")
        self.results = results

        detections = []
        for result in results:
            for box in result.boxes:
                cls = int(box.cls[0].item())       # Class index
                conf = float(box.conf[0].item())   # Confidence score
                xyxy = box.xyxy[0].tolist()        # Bounding box coordinates [x1, y1, x2, y2]

                detections.append({
                    "class": cls,
                    "confidence": conf,
                    "box": xyxy
                })

        # annotated_frame = results[0].plot()  # Get annotated frame with detections
        return detections

    def save_result(self, frame, output_path):
        """Save the annotated frame as an image."""
        if self.save_dir and output_path:
            save_path = osp.join(self.save_dir, output_path)
        else:
            save_path = osp.join(self.save_dir, "detection_result.jpg")

        cv2.imwrite(save_path, frame)
        # print(f"Detection result saved at {save_path}")
