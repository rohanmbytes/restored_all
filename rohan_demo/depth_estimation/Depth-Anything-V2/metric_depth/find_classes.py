from ultralytics import YOLO
import numpy as np

# NOTE: Change the path to your YOLO engine and image
det_model = YOLO("/home/bytes/rohan_demo/depth_estimation/Depth-Anything-V2/metric_depth/yolov8n.engine")
results = det_model("/home/bytes/rohan_demo/frame_1000.jpg", verbose=False)

# Extract the class IDs
if results and getattr(results[0], 'boxes', None) is not None:
    cls_attr = getattr(results[0].boxes, 'cls', None)
    cls = cls_attr.cpu().numpy().astype(int)
    print("Raw Detected Class IDs:", np.unique(cls))
else:
    print("No detections found by YOLO model.")