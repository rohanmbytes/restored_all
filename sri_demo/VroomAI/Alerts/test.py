import numpy as np
import argparse
import matplotlib.pyplot as plt
import time
import cv2
import cloudpickle
import msgpack
import clrnet

import ecal.core.core as ecal_core
from ecal.core.publisher import ProtoPublisher
from ecal.core.subscriber import ProtoSubscriber

import pathlib as Path
import pickle
import os, sys

sys.path.append(str(Path.Path(__file__).absolute().parent.parent)+"/")
import proto_messages.schemas.proto.data_pb2 as _data


# Callback for receiving messages
def callback(topic_name,msg, time):
    deserialized_data = pickle.loads(msg.data)

    # deserialized_data = cloudpickle.loads(msg.data)
    print("running callback")

if __name__ == "__main__":
  # initialize eCAL API. The name of our Process will be
  # "Python Protobuf Subscriber"
  ecal_core.initialize(sys.argv, "blindspot_publisher")

  # Create a Protobuf Publisher that publishes on the topic
  # "hello_world_python_protobuf_topic". The second parameter tells eCAL which
  # datatype we are expecting to receive on that topic.
  sub = ProtoSubscriber("lane_points", _data.Data)

  # Set the Callback
  sub.set_callback(callback)
  
  # Just don't exit
  while ecal_core.ok():
    time.sleep(0.5)
  
  # finalize eCAL API
  ecal_core.finalize()
