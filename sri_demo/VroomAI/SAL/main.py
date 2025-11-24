from virtual_cam.virtual_cam import VirtualCam
import cv2
import sys
import os
import time
import numpy as np
import argparse
import pickle
import pathlib as Path

# OLD ECAL API
import ecal.core.core as ecal_core
from ecal.core.publisher import ProtoPublisher

# Add VroomAI root path for proto_messages
sys.path.append(str(Path.Path(__file__).absolute().parent.parent))

import proto_messages.schemas.proto.data_pb2 as _data

# Initialize eCAL (OLD style)
ecal_core.initialize("image_publisher")
pub_img = ProtoPublisher("image", _data.Data)


def fix_frame_format(frame):
    if frame is None:
        return None

    if len(frame.shape) == 2 or frame.shape[2] == 1:
        print("[INFO] Converting GRAY → BGR")
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    if frame.shape[2] == 2:
        print("[INFO] Converting YUYV → BGR")
        return cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_YUY2)

    if len(frame.shape) == 2 and frame.shape[0] % 3 != 0:
        print("[INFO] Converting NV12 → BGR")
        return cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_NV12)

    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str,
                        help="Path to video, image directory, or 'camera' or 'camera1'")
    parser.add_argument("--fps", type=int, default=30,
                        help="Frames per second")
    args = parser.parse_args()

    vis = False

    vc = VirtualCam(args.source, args.fps)

    i = 0
    printed = False

    while True:
        frame = vc.read_frame()

        if frame is None:
            print(f"\n[Info] Source ended at packet {i}. Restarting loop...", flush=True)
            vc.release()
            vc = VirtualCam(args.source, args.fps)
            continue

        if not printed:
            print("Publisher frame info:", type(frame), frame.shape, frame.dtype)
            printed = True

        frame = fix_frame_format(frame)

        image_bytes = pickle.dumps(frame)
        image_proto = _data.Data()
        image_proto.data = image_bytes
        pub_img.send(image_proto)

        i += 1
        print(f"published {i} packets", end="\r", flush=True)

        if vis:
            cv2.imshow("VirtualCam", frame)
            if cv2.waitKey(int(1000 / args.fps)) & 0xFF == ord('q'):
                break

    vc.release()
    if vis:
        cv2.destroyAllWindows()