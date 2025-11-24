from blindspot import BlindSpotDetection
from collsion_alert import CollisionAlert
import open3d as o3d
import numpy as np
import argparse
import matplotlib.pyplot as plt
import time
import cv2
from lane_assist import LaneAssit
import ecal.core.core as ecal_core
from ecal.core.publisher import ProtoPublisher
import ecal.core.core as ecal_core
from ecal.core.subscriber import ProtoSubscriber
import pathlib as Path
import pickle
import os, sys
sys.path.append(str(Path.Path(__file__).absolute().parent.parent)+"/")

# from perception.depth.Rtmonodepth.depth import DepthPredictor
import proto_messages.schemas.proto.data_pb2 as _data
import dill

ecal_core.initialize(sys.argv, "blindspot_publisher")

class AlertsRunner:
    def __init__(self):
        self.laneAssit = LaneAssit()
        self.blindspotdetector = BlindSpotDetection()
        self.collsiondetector = CollisionAlert()

        self.subscriber = ProtoSubscriber("homo_points", _data.Data)
        #self.subscriber =  ProtoPublisher("bounding_boxes", _data.Data)
        self.subscriber.set_callback(self.bounding_box_callback)
        self.subscriber_lane = ProtoSubscriber("lane_points", _data.Data)
        self.subscriber_lane.set_callback(self.lane_callback)
        self.subscriber_lane = ProtoSubscriber("prediction", _data.Data)
        self.subscriber_lane.set_callback(self.prediction)
        self.pub_alert = ProtoPublisher("alert", _data.Data)

        self.threed_bounding_points = []
        self.points = []
        self.collsionalert = False
        self.prediction_data = None
        self.lane_points = []
    def prediction(self, topic_name, msg, time):
        self.prediction_data = pickle.loads(msg.data)
        print(self.prediction)
    def lane_callback(self, topic_name, msg, time):

        # serialized_data = bytes.fromhex(msg.data)  # Convert hex string back to bytes
        deserialized_data = pickle.loads(msg.data)
        # print("*******",deserialized_data[0])
        nested_lanes = [lane.points.tolist() for lane in deserialized_data[0]]
        
        print("*******",nested_lanes)
        self.lane_points  = nested_lanes

        # print(self.lane_points)
        # self.lanes_points = [np.array(lane) for lane in self.lane_points]

        print(self.lane_points)

    '''
    def bounding_box_callback(self, topic_name, msg, time):
        self.threed_bounding_points  = pickle.loads(msg.data)
        self.points = []
        desired_cls = None 
        print("received")
        for detection in self.threed_bounding_points:
            if detection['class'] == desired_cls:
                mask = detection['mask']
                mask_uint8 = mask.astype(np.uint8)
                contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                print("received")
                for contour in contours:
                    # Select the point with the maximum y value.
                    lowest_point = contour[contour[:, :, 1].argmax()][0]
                    print(lowest_point)
                    H = homography.load_homography_from_yaml('homography.yaml')
                    point = homography.apply_homography_to_point(lowest_point, H)
                    self.points.append(point)

    '''


    def bounding_box_callback(self, topic_name, msg, time):
        self.threed_bounding_points  = pickle.loads(msg.data)
        #print("received homography points from mapping", self.threed_bounding_points)
        for point in self.threed_bounding_points:
           self.points.append(point)


    # def bounding_box_callback(self, topic_name, msg, time):
    #     self.threed_bounding_points  = pickle.loads(msg.data)
    #     self.points = []
    #     for detection in self.threed_bounding_points:
    #         print(detection,detection)
    #         #bbox = detection["box"]
    #         #x1, y1, x2, y2 = map(int, bbox)
    #         #middle_x = (x1 + x2) / 2
    #         #bottom_y = max(y1, y2)
    #         #point  = (middle_x, bottom_y)
    #         point = detection
    #         H = homography.load_homography_from_yaml('homography.yaml')
    #         point = homography.apply_homography_to_point(point, H)
    #         self.points.append(point)


    def alerts(self):
        # does_intersect = bbox_intersects_circle(
        #             cx_f, cy_f, w_f, h_f,
        #             bottom_center_x, bottom_center_y,
        #             RADIUS
        #         )
        #         if does_intersect:
        #             print(
        #                 f"[Frame {frame_idx}] TrackID {track_id}: in {FUTURE_SECS}s => "
        #                 f"bounding box intersects circle of radius {RADIUS} near bottom-center!"
        #             )
        #         else:
        #             print("No collsion detected")
        if self.prediction_data is not None:
            print("prediction data")
            for preds in self.prediction_data:
                if preds is not None:
                    self.collsionalert = self.collsiondetector.bbox_intersects_circle(preds)
                    break


        blind_spot_alert,collision_alert = self.blindspotdetector.check_proximity_alert(self.points) ,self.laneAssit.check_lane_alert((0,0),self.lane_points)

        print(blind_spot_alert,"blind spot alert")
        print(collision_alert,"collision alert")

        alert_bytes = pickle.dumps([blind_spot_alert,collision_alert])
        alert_proto = _data.Data()
        alert_proto.data = alert_bytes
        self.pub_alert.send(alert_proto)

        return  blind_spot_alert,collision_alert

def main():
    # Create an instance of BlindSpotDetection
    detector = AlertsRunner()

    # Suppose you've computed 3D points from bounding boxes
    # Here are some example detections
    while True:
    # Example detections for the left side
    # Check for proximity alerts with default thresholds (x=0.5, z=3.0)
        #blind_spot_alert, collsion_alert,lane_assit  = detector.alerts()
        blind_spot_alert, collsion_alert  = detector.alerts()

        # if collsion_alert:
        #  print(collsion_alert,"collision alert")
        #print(lane_assit)

    # Print the result
    # Possible output:
    # {"alert": "Objects detected on both sides!", "side": "both"}

if __name__ == "__main__":
    main()
