import sys
import pathlib as Path
import time
import cv2
import pickle

# Add VroomAI root so proto_messages can be imported
VROOMAI_ROOT = Path.Path(__file__).absolute().parent.parent
sys.path.append(str(VROOMAI_ROOT))

import ecal.core.core as ecal_core
from ecal.core.subscriber import ProtoSubscriber
import proto_messages.schemas.proto.data_pb2 as _data


# Correct decoding for old eCAL bindings
def decode_frame(msg):
    # Convert protobuf byte field → clean Python bytes
    clean_bytes = bytes(msg.data)   # <<< THIS FIXES CORRUPTION
    frame = pickle.loads(clean_bytes)
    return frame


# Callback
def on_image(topic_name, msg, ts):
    try:
        frame = decode_frame(msg)

        print("Frame received:", frame.shape, frame.dtype)

        cv2.imshow("sub", frame)
        cv2.waitKey(1)

    except Exception as e:
        print("Error:", e)


# Init old eCAL
ecal_core.initialize("image_sub_test")

sub = ProtoSubscriber("image", _data.Data)
sub.set_callback(on_image)

print("Listening…")

while ecal_core.ok():
    time.sleep(0.01)

ecal_core.finalize()