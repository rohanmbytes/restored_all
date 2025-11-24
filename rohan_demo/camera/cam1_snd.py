import ecal.core.core as ecal_core
from ecal.core.publisher import ProtoPublisher
from proto.camera_frame_pb2 import Data as CameraMsg
import sys
import cv2
import numpy as np

# --- CONFIGURATION ---
TOPIC_NAME = "camera1"        # CHANGED: Must match ttc_camera.py (was camera2)
CAMERA_INDEX = 0              # 0 is usually the default USB/MIPI camera
CAM_WIDTH = 1920              # Must match ttc_camera.py expectation
CAM_HEIGHT = 1080
# ---------------------

def main():
    # 1. Initialize eCAL
    print(f"Initializing eCAL node: LiveCameraPublisher...")
    ecal_core.initialize(sys.argv, "LiveCameraPublisher")

    # 2. Open the Live Camera
    print(f"Opening Camera {CAMERA_INDEX}...")
    cap = cv2.VideoCapture(CAMERA_INDEX)

    # Force the resolution to match your TTC model
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

    if not cap.isOpened():
        print("ERROR: Could not open camera. Check connection or index.")
        sys.exit(1)

    # Verify actual resolution
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera started at: {w}x{h}")

    # 3. Create Publisher
    publisher = ProtoPublisher(TOPIC_NAME, CameraMsg)
    msg = CameraMsg()

    print(f"Publishing to topic: '{TOPIC_NAME}' (Press Ctrl+C to stop)")

    try:
        while ecal_core.ok():
            ret, frame = cap.read()
            if not ret:
                print("Error reading frame")
                break

            # ---------------------------------------------------------
            # CRITICAL FORMATTING STEP
            # ttc_camera.py expects raw UYVY bytes, NOT BGR, NOT Pickle
            # ---------------------------------------------------------
            
            # 1. Resize if necessary (safety check)
            if frame.shape[1] != CAM_WIDTH or frame.shape[0] != CAM_HEIGHT:
                frame = cv2.resize(frame, (CAM_WIDTH, CAM_HEIGHT))

            # 2. Convert BGR -> UYVY
            # (This matches the 'cv2.COLOR_YUV2BGR_UYVY' in the receiver)
            uyvy_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_UYVY)

            # 3. Get Raw Bytes (No Pickle!)
            # We use .tobytes() because the receiver uses np.frombuffer()
            msg.data = uyvy_frame.tobytes()

            # 4. Publish
            publisher.send(msg)

            # Optional: Show what we are sending
            # cv2.imshow("Live Feed Sender", frame)
            # if cv2.waitKey(1) & 0xFF == ord('q'):
            #     break

    except KeyboardInterrupt:
        print("\nStopping...")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        ecal_core.finalize()
        print("eCAL Finalized.")

if __name__ == "__main__":
    main()