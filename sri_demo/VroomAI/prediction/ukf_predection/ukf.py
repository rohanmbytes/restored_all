import cv2
import numpy as np
from ultralytics import YOLO

############################
# 1) UKF for Bounding Boxes
############################
class UKFBoundingBox:
    """
    Unscented Kalman Filter to track a 2D bounding box:
    State x = [cx, cy, vx, vy, w, h, vw, vh].
    """
    def __init__(self, dt=1.0/30, process_noise_std=0.2, measurement_noise_std=1.0):
        self.dt = dt
        self.n_x = 8   # [cx, cy, vx, vy, w, h, vw, vh]
        self.n_z = 4   # [cx, cy, w, h]
        
        # UKF sigma-point hyperparameters
        self.alpha = 1e-3
        self.beta = 2.0
        self.kappa = 0.0
        
        # State and covariance
        self.x = np.zeros(self.n_x)                # current mean
        self.P = np.eye(self.n_x) * 10.0           # current covariance
        
        # Process and measurement noise
        self.Q = np.eye(self.n_x) * (process_noise_std**2)
        self.R = np.eye(self.n_z) * (measurement_noise_std**2)
        
        # Precompute sigma-point weights
        self.weights_mean, self.weights_cov = self._compute_weights()

    def _compute_weights(self):
        lambda_ = self.alpha**2 * (self.n_x + self.kappa) - self.n_x
        c = 0.5 / (self.n_x + lambda_)
        wm = np.full(2*self.n_x + 1, c)
        wc = np.full(2*self.n_x + 1, c)
        wm[0] = lambda_ / (self.n_x + lambda_)
        wc[0] = lambda_ / (self.n_x + lambda_) + (1.0 - self.alpha**2 + self.beta)
        return wm, wc

    def set_initial_state(self, x_init):
        """x_init = [cx, cy, vx, vy, w, h, vw, vh]."""
        self.x = np.array(x_init, dtype=float)

    def set_initial_covariance(self, P_init):
        self.P = P_init

    def get_bbox_estimate(self):
        """Return [cx, cy, w, h] from the current state estimate."""
        return [self.x[0], self.x[1], self.x[4], self.x[5]]

    def predict(self, dt=None):
        if dt is None:
            dt = self.dt
        sigma_pts = self._generate_sigma_points(self.x, self.P)
        sigma_pts_pred = self._predict_sigma_points(sigma_pts, dt)
        x_pred, P_pred = self._compute_mean_and_cov(sigma_pts_pred)
        P_pred += self.Q
        self.x, self.P = x_pred, P_pred
        
    def update(self, z):
        """z = [cx_meas, cy_meas, w_meas, h_meas]."""
        sigma_pts = self._generate_sigma_points(self.x, self.P)
        
        # Transform sigma points into measurement space
        Z_sigma = []
        for sp in sigma_pts:
            Z_sigma.append([sp[0], sp[1], sp[4], sp[5]])  # [cx, cy, w, h]
        Z_sigma = np.array(Z_sigma)
        
        # Predicted measurement mean, covariance
        z_pred, S = self._compute_mean_and_cov(Z_sigma, measurement=True)
        S += self.R
        
        # Cross covariance X-Z
        cross_cov = np.zeros((self.n_x, self.n_z))
        for i, sp in enumerate(sigma_pts):
            dx = sp - self.x
            dz = Z_sigma[i] - z_pred
            cross_cov += self.weights_cov[i] * np.outer(dx, dz)

        # Kalman gain
        K = cross_cov @ np.linalg.inv(S)
        
        # Update state
        z_resid = z - z_pred
        self.x = self.x + K @ z_resid
        self.P = self.P - K @ S @ K.T

    def predict_for_duration(self, duration):
        """
        Predict forward in time WITHOUT measurement updates for a given duration (seconds).
        Returns [cx_f, cy_f, w_f, h_f] for that future time.
        (This does not permanently alter the filter's state.)
        """
        # Save current state
        x_backup = self.x.copy()
        P_backup = self.P.copy()

        # Single big step dt=duration
        self.predict(dt=duration)
        cx_f, cy_f, w_f, h_f = self.get_bbox_estimate()

        # Restore original state
        self.x = x_backup
        self.P = P_backup

        return [cx_f, cy_f, w_f, h_f]

    def _generate_sigma_points(self, x, P):
        lambda_ = self.alpha**2 * (self.n_x + self.kappa) - self.n_x
        sigma_pts = []
        U = np.linalg.cholesky((self.n_x + lambda_) * P)
        
        sigma_pts.append(x)
        for i in range(self.n_x):
            sigma_pts.append(x + U[:, i])
            sigma_pts.append(x - U[:, i])
        return np.array(sigma_pts)

    def _predict_sigma_points(self, sigma_pts, dt):
        predicted = []
        for sp in sigma_pts:
            cx, cy, vx, vy, w, h, vw, vh = sp
            # Position update
            cx_new = cx + vx * dt
            cy_new = cy + vy * dt
            # Velocity remains the same
            vx_new = vx
            vy_new = vy
            # Width/height update
            w_new = w + vw * dt
            h_new = h + vh * dt
            vw_new = vw
            vh_new = vh
            predicted.append([cx_new, cy_new, vx_new, vy_new, w_new, h_new, vw_new, vh_new])
        return np.array(predicted)

    def _compute_mean_and_cov(self, sigma_pts, measurement=False):
        if measurement:
            dim = self.n_z
        else:
            dim = self.n_x
        
        mean = np.zeros(dim)
        for i, sp in enumerate(sigma_pts):
            mean += self.weights_mean[i] * sp
        
        cov = np.zeros((dim, dim))
        for i, sp in enumerate(sigma_pts):
            diff = sp - mean
            cov += self.weights_cov[i] * np.outer(diff, diff)
        
        return mean, cov


##############################
# 2) Geometry Helper Function
##############################


######################
# 3) Main YOLO + UKF
######################
def main():
    # Load YOLOv8 model
    model = YOLO("yolov8n.pt")

    # Load video
    video_path = "/home/ubuntu/Nehal/test_gen.mp4"
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Bottom-center of the image
    bottom_center_x = frame_width / 2.0
    bottom_center_y = float(frame_height)

    # Circle radius
    RADIUS = 30.0
    # Future horizon
    FUTURE_SECS = 2.0

    # Output video (optional)
    out = cv2.VideoWriter("tracked_output.mp4",
                          cv2.VideoWriter_fourcc(*'mp4v'),
                          fps,
                          (frame_width, frame_height))
    
    # Dictionary of UKFs: track_id -> UKFBoundingBox
    trackers = {}
    dt = 1.0 / fps
    
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        # Perform detection+tracking with ByteTrack
        results = model.track(
            frame,
            persist=True,
            classes=[2, 3, 5, 7],  # e.g., cars, motorcycles, buses, trucks
            tracker="bytetrack.yaml"
        )

        if len(results) > 0 and results[0].boxes is not None:
            xyxys = results[0].boxes.xyxy.cpu().numpy()
            ids = (
                results[0].boxes.id.cpu().numpy() 
                if results[0].boxes.id is not None 
                else np.array([None]*len(xyxys))
            )

            for i, box in enumerate(xyxys):
                track_id = ids[i]
                if track_id is None:
                    continue
                
                x1, y1, x2, y2 = box
                cx_meas = (x1 + x2) / 2.0
                cy_meas = (y1 + y2) / 2.0
                w_meas = x2 - x1
                h_meas = y2 - y1

                # Create or update the UKF
                if track_id not in trackers:
                    ukf = UKFBoundingBox(dt=dt, process_noise_std=0.4, measurement_noise_std=1.0)
                    x_init = [cx_meas, cy_meas, 0, 0, w_meas, h_meas, 0, 0]
                    ukf.set_initial_state(x_init)
                    P_init = np.eye(8) * 100.0
                    ukf.set_initial_covariance(P_init)
                    trackers[track_id] = ukf
                else:
                    # Predict, then update
                    ukf = trackers[track_id]
                    ukf.predict(dt=dt)
                
                # Update with measurement
                z = np.array([cx_meas, cy_meas, w_meas, h_meas])
                ukf.update(z)

                # Get the current estimate (for drawing, etc.)
                cx_est, cy_est, w_est, h_est = ukf.get_bbox_estimate()

                # ------ 2-SECOND FUTURE PREDICTION ------
                cx_f, cy_f, w_f, h_f = ukf.predict_for_duration(FUTURE_SECS)

                # Check if the future bounding box intersects the circle
                does_intersect = bbox_intersects_circle(
                    cx_f, cy_f, w_f, h_f,
                    bottom_center_x, bottom_center_y,
                    RADIUS
                )
                if does_intersect:
                    print(
                        f"[Frame {frame_idx}] TrackID {track_id}: in {FUTURE_SECS}s => "
                        f"bounding box intersects circle of radius {RADIUS} near bottom-center!"
                    )
                else:
                    print("No collsion detected")
                # (Optional) draw bounding boxes
                # Green = YOLO detection
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)
                # Blue = UKF current estimate
                est_x1 = int(cx_est - w_est/2)
                est_y1 = int(cy_est - h_est/2)
                est_x2 = int(cx_est + w_est/2)
                est_y2 = int(cy_est + h_est/2)
                cv2.rectangle(frame, (est_x1, est_y1), (est_x2, est_y2), (255,0,0), 2)

                # Label with ID + note about future intersection
                txt = f"ID:{int(track_id)}"
                if does_intersect:
                    txt += " FUTURE->INTERSECT"
                cv2.putText(frame, txt, (est_x1, est_y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,0), 2)
        else:
            # No detections => just predict all existing trackers
            for ukf in trackers.values():
                ukf.predict(dt=dt)
        
        out.write(frame)
        # cv2.imshow("Tracking", frame)
        # if cv2.waitKey(1) & 0xFF == ord('q'):
        #     break
    
    cap.release()
    out.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
