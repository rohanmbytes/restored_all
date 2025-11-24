import argparse
from ecal.core.publisher import ProtoPublisher
import ecal.core.core as ecal_core
from ecal.core.subscriber import ProtoSubscriber
import os, sys
import pickle
import time

import numpy as np
import cv2
import pathlib as Path
from Rtmonodepth.depth  import DepthPredictor
sys.path.append(str(Path.Path(__file__).absolute().parent.parent.parent)+"/")

# from perception.depth.Rtmonodepth.depth import DepthPredictor
import proto_messages.schemas.proto.data_pb2 as _data

ecal_core.initialize(sys.argv, "rtmonodepth")
pub_depth  = ProtoPublisher("depth", _data.Data)

class DepthDetectorCLI:
    def __init__(self, model_path, args):
        self.detector = DepthPredictor(args.model)
        self.data = None
        ecal_core.initialize(sys.argv, "Mapping Receiver")
        # Create a Protobuf Subscriber for the first topic
        self.subscriber1 = ProtoSubscriber("image", _data.Data)
        self.subscriber1.set_callback(self.image_callback)
        ###
        # Susciber
        ###
    def image_callback(self, topic_name, msg, time_):
        image_bytes  = msg.data
        # print("image received")
        self.image  = pickle.loads(image_bytes)
        frame_depth = cv2.resize(self.image,(1242,374))
        t1 = time.time()
        self.data = self.detector.predict_depth(frame_depth)
        print("fps :", 1/(time.time()-t1))
        # print("running")


    def visulize(self,savedir):
        pass 

def main(video_path, model_path, visualize=False):
    DepthRunner = DepthDetectorCLI(model_path,args)
    while True:
        if args.savedir:
            # DepthRunner.visulize(args.savedir)
            d_bytes = pickle.dumps(DepthRunner.data)
            d_proto = _data.Data()
            d_proto.data = d_bytes
            pub_depth.send(d_proto)
            ##
            # Publisher
            ##
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", help="Path to input video")
    parser.add_argument("--model", help="Path to depth model directory")
    # parser.add_argument("--visualize", help="Enable visualization")
    parser.add_argument("--savedir", help="Save directory")
    args = parser.parse_args()


    main(args.video, args.model)
