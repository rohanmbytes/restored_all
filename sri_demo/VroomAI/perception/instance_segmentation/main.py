import argparse
import os
import sys
import time
import pickle
import numpy as np
import cv2
import pathlib as Path

from ecal.core.publisher import ProtoPublisher
from ecal.core.subscriber import ProtoSubscriber
import ecal.core.core as ecal_core

# Import the YOLOv8Segmentor instead of the detector.
from yoloinstance.instance_segmentation import YOLOv8Segmentor

import pathlib as Path
sys.path.append(str(Path.Path(__file__).absolute().parent.parent.parent)+"/")
import proto_messages.schemas.proto.data_pb2 as _data

# Initialize ECAL core for segmentation.
ecal_core.initialize("yolo_segmentation")

# Create a publisher for segmentation results.
# Hard‐coded publishers for front and back cameras
pub_segmentation_front   = ProtoPublisher("front_object_detection",     _data.Data)
pub_bounding_ids_front   = ProtoPublisher("front_object_detection_ids", _data.Data)
pub_segmentation_back    = ProtoPublisher("back_object_detection",      _data.Data)
pub_bounding_ids_back    = ProtoPublisher("back_object_detection_ids",  _data.Data)
pub_image_front    = ProtoPublisher("image_front",      _data.Data)
pub_image_back    = ProtoPublisher("image_back",  _data.Data)

class YOLOv8SegCLI:
    def __init__(self, args):
        """
        Initialize YOLOv8 segmentation for front and back cameras.
        """
        self.segmentor    = YOLOv8Segmentor(
            model_path=args.model,
            save_dir=args.savedir,
            show=not args.save_only
        )
        self.data_front   = None
        self.data_back    = None
        self.img_front   = None
        self.img_back    = None
        self.ids_front = None
        self.ids_back = None
        front_sub = ProtoSubscriber("camera2", _data.Data)
        back_sub  = ProtoSubscriber("camera1",  _data.Data)
        front_sub.set_callback(self.front_image_callback)
        back_sub.set_callback(self.back_image_callback)

    def front_image_callback(self, topic, msg, ts):
        raw   = pickle.loads(msg.data)
        frame = np.frombuffer(raw, dtype=np.uint8).reshape((1080, 1920, 2))
        img   = cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_UYVY)
        self.data_front,self.ids_front = self.segmentor.inference(img)
        self.img_front = self.ids_front[0].plot()

    def back_image_callback(self, topic, msg, ts):
        raw   = pickle.loads(msg.data)
        frame = np.frombuffer(raw, dtype=np.uint8).reshape((1080, 1920, 2))
        img   = cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_UYVY)
        self.data_back,self.ids_back  = self.segmentor.inference(img)
        self.img_back = self.ids_back [0].plot()

    def publish_results(self):
        # Front camera results
        if self.data_front is not None:
            seg_msg       = _data.Data(); seg_msg.data = pickle.dumps(self.data_front)
            pub_segmentation_front.send(seg_msg)
            ids_msg       = _data.Data(); ids_msg.data = pickle.dumps(self.ids_front)
            pub_bounding_ids_front.send(ids_msg)
            img_msg       = _data.Data(); img_msg.data = pickle.dumps(self.img_front)
            pub_image_front.send(img_msg)

        # Back camera results
        if self.data_back is not None:
            seg_msg       = _data.Data(); seg_msg.data = pickle.dumps(self.data_back)
            pub_segmentation_back.send(seg_msg)
            ids_msg       = _data.Data(); ids_msg.data = pickle.dumps(self.ids_back)
            pub_bounding_ids_back.send(ids_msg)
            img_msg       = _data.Data(); img_msg.data = pickle.dumps(self.img_back)
            pub_image_back.send(img_msg)


def main():
    parser = argparse.ArgumentParser(description="YOLOv8 Segmentation CLI")
    parser.add_argument('--model', required=True,
                        help="Path to the YOLOv8 segmentation model")
    parser.add_argument('--savedir', required=True,
                        help="Directory to save output images")
    parser.add_argument('--save_only', action='store_true',
                        help="Save results without displaying")
    args = parser.parse_args()

    yolo_cli = YOLOv8SegCLI(args)

    try:
        # Continuously publish segmentation results.
        while True:
            yolo_cli.publish_results()
            time.sleep(0.001)  # Adjust sleep time as needed.
    except KeyboardInterrupt:
        print("Exiting segmentation CLI.")
    finally:
        ecal_core.finalize()


if __name__ == '__main__':
    main()
