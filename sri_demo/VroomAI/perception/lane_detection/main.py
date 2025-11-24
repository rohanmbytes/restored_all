import argparse
from CLRnet.lane_detector import LaneDetector
import cv2
import time
import os
from tqdm import tqdm
from ecal.core.publisher import ProtoPublisher
import ecal.core.core as ecal_core
from ecal.core.subscriber import ProtoSubscriber
import os, sys
import pickle
import pathlib as Path
import numpy as np
import cv2
sys.path.append(str(Path.Path(__file__).absolute().parent.parent.parent)+"/")
import proto_messages.schemas.proto.data_pb2 as _data
import dill
import cloudpickle
import msgpack


ecal_core.initialize(sys.argv, "Lanedetection_publisher")
pub_lanes  = ProtoPublisher("lane_points", _data.Data)

def parse_lane_data(lane_data):
    """
    Parses the structured lane data and extracts lane points.
    
    Parameters:
    lane_data (list): Raw lane data structured as [[[Lane] [...]]]
    
    Returns:
    list of np.array: Extracted lane coordinates as numpy arrays.
    """
    lanes = []
    # print("eafaereafeagegaegwgageeee")
    if lane_data:
        for lane in lane_data:
            # print("eafaereafeagegaegwgageeee")
            if isinstance(lane, list):  # Ensure it's a valid list
                numeric_data = []
                # print("efaeafaefaefaefaefafas")
                # print(lane)
                for item in lane:
                    print(item)
                    if isinstance(item[0], list):  # Only keep numerical lists
                        # print("eeeeeeeee", item)
                        numeric_data.append(item)
                lanes.append(numeric_data)  # Keep as a list (not NumPy array)

        return lanes
    else:
        return []

class LaneDetectorCLI:
    def __init__(self, args):
        self.detector = LaneDetector(args.config, args.model, show=not args.save_only, save_dir=args.savedir, save_only=args.save_only)
        ecal_core.initialize(sys.argv, "Mapping Receiver")
        # Create a Protobuf Subscriber for the first topic
        self.data = None
        self.subscriber1 = ProtoSubscriber("image", _data.Data)
        self.subscriber1.set_callback(self.image_callback)
    def image_callback(self, topic_name, msg, time_):
        image_bytes  = msg.data
        self.image  = pickle.loads(image_bytes)
        t1 = time.time()
        self.data = self.detector.inference(self.image)
        print("fps :", 1/(time.time()-t1))


    def visulize(self):
        pass
        # self.detector.save_result(image)


def main():
    parser = argparse.ArgumentParser(description="Lane Detection System")
    parser.add_argument('--config', required=True, help="Path to the config file")
    parser.add_argument('--model', required=True, help="Path to the trained model")
    parser.add_argument('--savedir', required=True, help="Directory to save output images")
    parser.add_argument('--save_only', action='store_true', help="Save results without displaying")

    args = parser.parse_args()

    

    LaneRunner = LaneDetectorCLI(args=args)
    while True:
        pass
        # lanes = parse_lane_data(LaneRunner.data)
        lanes = LaneRunner.data
        # print("lane type ", type(lanes))
        # # lanes_serializable = [lane.tolist() for lane in lanes]
        ll_bytes = pickle.dumps(lanes, protocol=2)
        # ll_bytes = cloudpickle.dumps(lanes)

        # # # ll_bytes = ll_bytes.hex()
        # # print("****************")
        # # print(LaneRunner.data)
        ll_proto = _data.Data()
        ll_proto.data = ll_bytes
        pub_lanes.send(ll_proto)
        ##
        # Publish LaneRunner.data
        ##

    

if __name__ == '__main__':
    main()
