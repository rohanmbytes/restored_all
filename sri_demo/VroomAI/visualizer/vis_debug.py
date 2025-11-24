import signal
import open3d as o3d
import numpy as np
import argparse
import matplotlib.pyplot as plt
import time
import cv2
#from depthmap_tools import npy_to_ply
import ecal.core.core as ecal_core
from ecal.core.publisher import ProtoPublisher
import ecal.core.core as ecal_core
from ecal.core.subscriber import ProtoSubscriber
import pathlib as Path
import pickle
import os, sys


sys.path.append(str(Path.Path(__file__).absolute().parent)+"/")
print("getting the path-------------------")
print(str(Path.Path(__file__).absolute().parent)+"/")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print("Base dir--- ",BASE_DIR)
sys.path.append(BASE_DIR)

print(sys.path)

import proto_messages.schemas.proto.data_pb2 as _data


class debugger:

    def __init__(self,visu,out,homo_out):

      ecal_core.initialize(sys.argv,"visualize debugger")


      self.subscriber1 = ProtoSubscriber("image", _data.Data)
      self.subscriber1.set_callback(self.callback_topic1)


      self.subscriber2 = ProtoSubscriber("low_points",_data.Data)
      self.subscriber2.set_callback(self.callback_topic2)

      self.subscriber3 = ProtoSubscriber("lane_detection", _data.Data)
      self.subscriber3.set_callback(self.callback_topic3)

      self.subscriber4 = ProtoSubscriber("homo_points", _data.Data)
      self.subscriber4.set_callback(self.callback_topic4)


      self.subscriber5 = ProtoSubscriber("alert", _data.Data)
      self.subscriber5.set_callback(self.callback_topic5)


      self.image= None
      self.lanes_points = None
      self.low_points = np.array([])
      self.homo_points = np.array([])
      self.visu = visu
      self.out = out
      self.homo_out = homo_out
      self.grid = None
      self.alert_msg = None

    def callback_topic1(self, topic_name, msg, time):

        self.image = pickle.loads(msg.data)
        #print("image received from perception")


    def callback_topic2(self, topic_name, msg, time):

        self.low_points  = pickle.loads(msg.data)
        #print("received lowest points from percption")


    def callback_topic3(self, topic_name, msg, time):

        self.lanes_points = pickle.loads(msg.data)
        #print("lane points")


    def callback_topic4(self, topic_name, msg, time):

        self.homo_points = pickle.loads(msg.data)
        #print("homography points from mapping")


    def callback_topic5(self, topic_name, msg, time):

        self.alert_msg = pickle.loads(msg.data)
        print("alerts for vehicle", self.alert_msg)



    def visualizer(self):


     if self.visu:
 


       self.grid = self.image.copy() if self.image is not None else None 
       if (self.image is not None) and (self.low_points is not None):


         if self.image.dtype != np.uint8:
             self.image = self.image.astype(np.uint8)  # Convert to 8-bit format

         image = cv2.resize(self.image.copy(),(720,720),interpolation=cv2.INTER_CUBIC)
         for point in self.low_points:
           cv2.circle(image, point, 5, (0, 0, 255), -1)

         if self.alert_msg is not None:
          #print(self.alert_msg[0],self.alert_msg[1],"blind spot and collision alert")
          if (self.alert_msg[0]["side"] == "right") or (self.alert_msg[0]["side"] == "left"):

            #print(self.alert_msg[0],"blind spot alert")
            if self.alert_msg[0]["side"] == "right":
               text_position = (0, 350)
            elif self.alert_msg[0]["side"] == "left":
                text_position = (350,0)
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1
            font_color = (0, 255, 0)
            thickness = 2
            line_type = cv2.LINE_AA
            cv2.putText(image,f'blind spot {self.alert_msg[0]["side"]}', text_position, font, font_scale, font_color, thickness, line_type)

          elif self.alert_msg[1]:

            #print(self.alert_msg[1],"collision alert")
            text_position = (100, 100)
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1
            font_color = (0, 255, 0)
            thickness = 2
            line_type = cv2.LINE_AA
            cv2.putText(image,"collision alert", text_position, font, font_scale, font_color, thickness, line_type)


         self.out.write(image)

       if (self.homo_points is not None) and (self.grid is not None) :


         if self.grid.dtype != np.uint8:
             self.grid = self.grid.astype(np.uint8)  # Convert to 8-bit format

         self.grid = cv2.resize(self.grid,(720,720),interpolation=cv2.INTER_CUBIC)
         for point in self.homo_points:
           #print(point,"point")

           if point[0] >= 0 and point[1] >= 0:
             cv2.circle(self.grid, tuple(map(int, point[:2])), 5, (0, 0, 255), -1)


         self.homo_out.write(self.grid)




def signal_handler(sig, frame):

    """Handles Ctrl+C gracefully"""
    print("\nTermination signal received. Exiting...")
    global running
    running = False


if __name__ =="__main__":

   visu = True
   fourcc = cv2.VideoWriter_fourcc(*'mp4v')
   width,height=720,720
   out = cv2.VideoWriter('low_points.mp4', fourcc, 20, (width, height))
   homo_out = cv2.VideoWriter('homo_points.mp4', fourcc, 20, (width, height))

   subscriber = debugger(visu,out,homo_out)

   signal.signal(signal.SIGINT, signal_handler)

   running = True

   while running:

     subscriber.visualizer()

   out.release()
   homo_out.release()






