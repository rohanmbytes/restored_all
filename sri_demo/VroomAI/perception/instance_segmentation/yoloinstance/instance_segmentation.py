import os
import os.path as osp
import cv2
import numpy as np

import torch
from ultralytics import YOLO


class YOLOv8Segmentor:
    def __init__(self, model_path="yolo11n-seg.pt", save_dir=None, show=False):
        """
        Initialize the YOLO segmentation model.
        
        Args:
            model_path (str): Path to the YOLO segmentation model.
            save_dir (str): Directory to save output images.
            show (bool): If True, display the output.
        """
        print(model_path)
        self.model = YOLO(model_path)  # Load the segmentation model
        self.save_dir = save_dir
        self.show = show
        self.results = None
        if self.save_dir and not osp.exists(self.save_dir):
            os.makedirs(self.save_dir)

    def preprocess(self, frame):
        """ 
        Preprocess the input frame.
        
        Args:
            frame (str or np.ndarray): File path to an image or the image itself.
            
        Returns:
            np.ndarray: The preprocessed frame in RGB format.
        """
        if isinstance(frame, str):
            frame = cv2.imread(frame)
        if frame is None:
            raise ValueError("Invalid frame provided for preprocessing.")
        dst_size = (1920//4, 1080//4)
        frame_resized = cv2.resize(frame, dst_size, interpolation=cv2.INTER_LINEAR)
    
        # 3. Convert BGR→RGB for the model
        # Convert from BGR (OpenCV default) to RGB (model expected format)
        return cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)

    def inference(self, frame):
        """
        Run segmentation on a single frame and extract masks.
        
        Args:
            frame (str or np.ndarray): The input frame or path to the frame.
            
        Returns:
            list of dict: Each dictionary contains the mask (as a numpy array),
                          along with optional confidence and class information.
        """
        # Preprocess the frame
        if frame is None:
            # print("NOne ha bc")
            raise ValueError("Invalid frame provided for inference.")
        # cv2.imwrite("frame.jpg", frame)  # Saves as a JPG file
        frame_rgb = self.preprocess(frame)
        
        # Run the segmentation model
        # results = self.model(frame_rgb)
        results = self.model.track(frame_rgb,device=0,persist=True)
        self.results = results
        
        
        segmentation_results = []
        if results and results[0].boxes is not None:
            # masks_obj = results[0].masks
            boxes_xyxy = results[0].boxes.xyxy  # shape [N,4]
            for i, box in enumerate(boxes_xyxy):
                # Confidence & class (if available)
                conf = results[0].boxes.conf[i].item() if hasattr(results[0].boxes, 'conf') else None
                cls  = int(results[0].boxes.cls[i].item()) if hasattr(results[0].boxes, 'cls') else None

                # Convert tensor to numpy if needed
                if torch.is_tensor(box):
                    box = box.cpu().numpy()
                x_min, y_min, x_max, y_max = box[:4]

                # Calculate width and height (scale back to original image size)
                width  = (x_max - x_min) * 4.0
                height = (y_max - y_min) * 4.0

                segmentation_results.append({
                    "confidence": conf,
                    "class": cls,
                    "xyxy": [x_min, y_min, x_max, y_max]  # width & height instead of center coords
                })
        return segmentation_results,results

    def save_result(self, frame, output_path):
        """
        Save the provided frame to disk.
        
        Args:
            frame (np.ndarray): The frame (possibly annotated) to save.
            output_path (str): The filename for the saved image.
        """
        if self.save_dir and output_path:
            save_path = osp.join(self.save_dir, output_path)
        else:
            save_path = osp.join(self.save_dir, "segmentation_result.jpg")
        cv2.imwrite(save_path, frame)
        # Optionally, you can add a print statement to confirm saving:
        print(f"Segmentation result saved at {save_path}")


