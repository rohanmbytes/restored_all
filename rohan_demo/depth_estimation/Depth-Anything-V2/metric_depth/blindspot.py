import sys
import cv2
import time
import pickle
import numpy as np

# --- ECAL Imports ---
import ecal.core.core as ecal_core
from ecal.core.subscriber import ProtoSubscriber
import proto.camera_frame_pb2 as _data


# =============================================================================
# BLIND SPOT DETECTOR CLASS
# =============================================================================
class BlindSpotDetection:
    """
    Simple left/right proximity alert based on 3D points.
    Points format: [[x, z], [x2, z2], ...]
    """

    def __init__(self):
        self.x_threshold = 0.2   # meters left/right
        self.z_threshold = 3.0   # forward distance threshold

    def check_proximity_alert(self, points):
        left = False
        right = False

        for x, z in points:
            if abs(x) > self.x_threshold and z < self.z_threshold:
                if x > 0:
                    right = True
                else:
                    left = True

        if left and right:
            return {"alert": "Objects on both sides!", "side": "both"}
        elif left:
            return {"alert": "Object on the LEFT!", "side": "left"}
        elif right:
            return {"alert": "Object on the RIGHT!", "side": "right"}
        else:
            return None


# =============================================================================
# ECAL CAMERA FEED + ALERT LOOP
# =============================================================================
def run_camera_feed():
    print("Initializing eCAL subscriber...")
    ecal_core.initialize("blindspot_detector")

    sub = ProtoSubscriber("image", _data.Data)
    bsd = BlindSpotDetection()

    print("Waiting for camera stream...")

    while ecal_core.ok():
        ret, msg, ts = sub.receive(100)

        if ret <= 0:
            continue

        try:
            # ------------------------------------------------------------
            # Decode frame (pickle)
            # ------------------------------------------------------------
            frame = pickle.loads(msg.data)
            if frame is None:
                continue

            H_raw, W_raw = frame.shape[:2]

            # Crop logic from calibration script (fixes green ghost)
            if W_raw > 1000:
                frame = frame[0:1080, 0:1920]

            display = frame.copy()

            # ------------------------------------------------------------
            # TODO: Replace with your actual 3D detection + depth pipeline
            # Here we simulate blind-spot objects for demonstration
            # ------------------------------------------------------------
            dummy_points = [
                [0.4, 2.0],     # object on RIGHT, 2m forward
                [-0.5, 2.5],    # object on LEFT, 2.5m forward
            ]

            result = bsd.check_proximity_alert(dummy_points)

            if result:
                print(result)
                cv2.putText(display, result["alert"], (50, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                            (0, 0, 255), 3)

            # ------------------------------------------------------------
            # Display
            # ------------------------------------------------------------
            cv2.imshow("Blind Spot Feed", display)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        except Exception as e:
            print("Frame error:", e)

    cv2.destroyAllWindows()
    ecal_core.finalize()
    print("eCAL finalized. Exiting.")


# =============================================================================
# MAIN ENTRY
# =============================================================================
if __name__ == "__main__":
    run_camera_feed()