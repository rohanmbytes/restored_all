import cv2
import os
import glob
import time

class VirtualCam:
    def __init__(self, source, fps=30):
        self.source = source
        self.fps = fps
        self.cap = None
        self.images = []
        self.image_index = 0
        self.is_camera = False

        # NEW: camera index support (camera, camera1, camera2, ...)
        if source.lower().startswith("camera"):
            if source.lower() == "camera":
                cam_index = 0
            else:
                cam_index = int(source[6:])   # "camera1" -> 1, "camera2" -> 2
            self.cap = cv2.VideoCapture(cam_index)
            self.is_camera = True

        elif isinstance(source, int):
            self.cap = cv2.VideoCapture(source)
            self.is_camera = True

        elif source.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
            self.cap = cv2.VideoCapture(source)

        elif os.path.isdir(source):
            self.images = sorted(glob.glob(os.path.join(source, "*.jpg")) +
                                 glob.glob(os.path.join(source, "*.png")))

        else:
            raise ValueError("Invalid source. Provide a camera, video file, or directory of images.")

    def read_frame(self):
        if self.cap:
            ret, frame = self.cap.read()
            if not ret:
                return None
            return frame

        elif self.images:
            if self.image_index >= len(self.images):
                self.image_index = 0
            frame = cv2.imread(self.images[self.image_index])
            self.image_index += 1
            return frame

        return None

    def run(self):
        while True:
            frame = self.read_frame()
            if frame is None:
                break

            cv2.imshow("VirtualCam", frame)

            if cv2.waitKey(int(1000 / self.fps)) & 0xFF == ord('q'):
                break

        self.release()
        cv2.destroyAllWindows()

    def release(self):
        if self.cap:
            self.cap.release()