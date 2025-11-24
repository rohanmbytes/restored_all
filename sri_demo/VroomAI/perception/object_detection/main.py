import argparse
import cv2
import os
from tqdm import tqdm
from ecal.core.publisher import ProtoPublisher
import ecal.core.core as ecal_core
from ecal.core.subscriber import ProtoSubscriber
import os, sys
import time
import pickle
import numpy as np
import cv2
import pathlib as Path
from YOLO.yolo import YOLOv8Detector  # Import the YOLOv8 detector class
sys.path.append(str(Path.Path(__file__).absolute().parent.parent.parent)+"/")
import proto_messages.schemas.proto.data_pb2 as _data

ecal_core.initialize("yolo")
pub_bounding  = ProtoPublisher("object_detection", _data.Data)
pub_bounding_ids  = ProtoPublisher("object_detection_ids", _data.Data)

class YOLOv8CLI:
    def __init__(self, args):
        """Initialize the YOLOv8 CLI with the detector."""
        self.detector = YOLOv8Detector(model_path=args.model, save_dir=args.savedir, show=not args.save_only)
        self.data = None  # Placeholder for detection results
        self.subscriber1 = ProtoSubscriber("image", _data.Data)
        self.subscriber1.set_callback(self.image_callback)
        ###
        # Susciber
        ###
    
        
        
    def image_callback(self, topic_name, msg, time_):
        image_bytes  = msg.data
        print("image_recived")
        self.image  = pickle.loads(image_bytes)
        t1 = time.time()
        self.data = self.detector.inference(self.image)
        print("fps :", 1/(time.time()-t1))

    def visualize(self, output_path):
        """Save the detection result."""
        if self.data is not None:
            self.detector.save_result(self.data, output_path)
        else:
            # print("No processed image to visualize. Ensure image_callback() is called first.")
            pass

def main():
    parser = argparse.ArgumentParser(description="YOLOv8 Object Detection System")
    parser.add_argument('--model', required=True, help="Path to the trained YOLOv8 model")
    # parser.add_argument('--mode', choices=['image'], required=True, help="Detection mode (only 'image' is supported)")
    # parser.add_argument('--input', required=True, help="Path to the input image file")
    parser.add_argument('--savedir', required=True, help="Directory to save output images")
    parser.add_argument('--save_only', action='store_true', help="Save results without displaying")

    args = parser.parse_args()

    # Initialize YOLOv8 CLI
    yolo_runner = YOLOv8CLI(args)

    # Process image
    

    while True:
        if args.savedir:
        # Save the output
            bb_bytes = pickle.dumps(yolo_runner.data)
            bb_proto = _data.Data()
            bb_proto.data = bb_bytes
            pub_bounding.send(bb_proto)
            bb_ids_bytes = pickle.dumps(yolo_runner.detector.results)
            bb_ids_proto = _data.Data()
            bb_ids_proto.data = bb_ids_bytes
            pub_bounding_ids.send(bb_ids_proto)
            pass
            # yolo_runner.visualize(output_path=os.path.join(args.savedir, "detection_result.jpg"))
            ## Publish yolo_runner.data

        # print("Object detection completed and result saved.")

if __name__ == '__main__':
    main()
