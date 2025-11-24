import cv2
import pickle
import numpy as np
from ecal.core.publisher import ProtoPublisher
import ecal.core.core as ecal_core
from ecal.core.subscriber import ProtoSubscriber
import sys
import pathlib as Path

from ukf_predection.ukf import UKFBoundingBox
sys.path.append(str(Path.Path(__file__).absolute().parent.parent) + "/")
import proto_messages.schemas.proto.data_pb2 as _data
ecal_core.initialize(sys.argv, "prediction Receiver")
# Hard-coded publishers for front and back predictions
pub_depth_front = ProtoPublisher("prediction_front", _data.Data)
pub_depth_back  = ProtoPublisher("prediction_back",  _data.Data)

class Predicter:
    def __init__(self, future_secs, dt, output_video=None):
        self.future_secs = future_secs
        self.dt          = dt
        self.output_video = output_video

        self.trackers_front = {}
        self.trackers_back  = {}
        self.results_front  = None
        self.results_back   = None
        self.frame_idx      = 0

        

        # Subscribe to front and back detection-ID topics
        self.sub_front = ProtoSubscriber("front_object_detection_ids", _data.Data)
        self.sub_front.set_callback(self.front_bb_ids_callback)

        self.sub_back = ProtoSubscriber("back_object_detection_ids", _data.Data)
        self.sub_back.set_callback(self.back_bb_ids_callback)

    def _process_and_publish(self, results, trackers, publisher):
        if results and len(results) > 0 and results[0].boxes is not None:
            xyxys = results[0].boxes.xyxy.cpu().numpy()
            ids   = (results[0].boxes.id.cpu().numpy()
                     if results[0].boxes.id is not None
                     else np.array([None] * len(xyxys)))

            predictions = []
            for i, box in enumerate(xyxys):
                track_id = ids[i]
                if track_id is None:
                    continue

                x1, y1, x2, y2 = box
                cx_meas = (x1 + x2) / 2.0
                cy_meas = (y1 + y2) / 2.0
                w_meas  = x2 - x1
                h_meas  = y2 - y1

                # create or update UKF for this track_id
                if track_id not in trackers:
                    ukf = UKFBoundingBox(
                        dt=self.dt,
                        process_noise_std=0.4,
                        measurement_noise_std=1.0
                    )
                    x_init = [cx_meas, cy_meas, 0, 0, w_meas, h_meas, 0, 0]
                    ukf.set_initial_state(x_init)
                    ukf.set_initial_covariance(np.eye(8) * 100.0)
                    trackers[track_id] = ukf
                else:
                    ukf = trackers[track_id]
                    ukf.predict(dt=self.dt)

                # measurement update
                z = np.array([cx_meas, cy_meas, w_meas, h_meas])
                ukf.update(z)

                # predict into the future
                cx_f, cy_f, w_f, h_f = ukf.predict_for_duration(self.future_secs)
                predictions.append((track_id, cx_f, cy_f, w_f, h_f))

            # serialize & publish
            buf      = pickle.dumps(predictions)
            msg      = _data.Data()
            msg.data = buf
            
            publisher.send(msg)

    def front_bb_ids_callback(self, topic_name, msg, time):
        self.results_front = pickle.loads(msg.data)
        
        self._process_and_publish(
            self.results_front,
            self.trackers_front,
            pub_depth_front
        )

    def back_bb_ids_callback(self, topic_name, msg, time):
        self.results_back = pickle.loads(msg.data)
        self._process_and_publish(
            self.results_back,
            self.trackers_back,
            pub_depth_back
        )

def main():
    FUTURE_SECS = 2.0
    dt = 1.0 / 30  # 30 FPS

    predicter = Predicter(future_secs=FUTURE_SECS, dt=dt)

    # spin forever
    while True:
        pass

if __name__ == "__main__":
    main()

