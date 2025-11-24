import sys
import time
import cv2
import pickle
import numpy as np
import ecal.core.core as ecal_core
from ecal.core.subscriber import ProtoSubscriber
import proto.camera_frame_pb2 as _data

# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------
SAVE_FILE = "calibration_data.npz"
VIDEO_OUTPUT = "calibration_video.avi"

# Checkerboard Settings
PATTERN_SIZE = (8, 6)   
SQUARE_SIZE  = 0.025    

# Sampling Settings
MIN_DELAY_BETWEEN_SAMPLES = 1.0  
REQUIRED_SAMPLES = 50           
MAX_ERROR_THRESHOLD = 1.0        # Target RMSE (Pixel error)

# ------------------------------------------------------------
# PREPARATION
# ------------------------------------------------------------
objp = np.zeros((PATTERN_SIZE[0] * PATTERN_SIZE[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:PATTERN_SIZE[0], 0:PATTERN_SIZE[1]].T.reshape(-1, 2)
objp = objp * SQUARE_SIZE

objpoints = [] 
imgpoints = [] 

if __name__ == "__main__":
    # --- ECAL SETUP ---
    ecal_core.initialize("calibration_tool")
    sub = ProtoSubscriber("image", _data.Data)
    
    print(f"Waiting for stream...")
    print(f"Target: {PATTERN_SIZE} Checkerboard")
    print(f"Goal:   {REQUIRED_SAMPLES} Samples")
    print(f"Video:  Recording to {VIDEO_OUTPUT}")

    last_capture_time = 0
    samples_taken = 0
    video_writer = None
    H, W = 0, 0 

    while ecal_core.ok():
        ret, msg, time_sent = sub.receive(100)

        if ret > 0:
            try:
                frame = pickle.loads(msg.data)
                if frame is None: continue
                
                # --------------------------------------------------------
                # PRE-PROCESSING
                # --------------------------------------------------------
                H_raw, W_raw = frame.shape[:2]
                
                # Crop if needed (Green Ghost Fix)
                if W_raw > 1000: 
                    frame = frame[0:1080, 0:1920]

                # REMOVED FLIP HERE as requested
                # frame = cv2.flip(frame, 1) 
                
                H, W = frame.shape[:2]

                # --- RECORD VIDEO ---
                if video_writer is None:
                    fourcc = cv2.VideoWriter_fourcc(*'MJPG') 
                    video_writer = cv2.VideoWriter(VIDEO_OUTPUT, fourcc, 20.0, (W, H))
                
                video_writer.write(frame)
                # --------------------------------------------------------
                
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                display_frame = frame.copy()
                
                found, corners = cv2.findChessboardCorners(gray, PATTERN_SIZE, None)

                curr_time = time.time()
                time_since_last = curr_time - last_capture_time
                
                if found:
                    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                    corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                    cv2.drawChessboardCorners(display_frame, PATTERN_SIZE, corners2, found)

                    if time_since_last > MIN_DELAY_BETWEEN_SAMPLES:
                        objpoints.append(objp)
                        imgpoints.append(corners2)
                        last_capture_time = curr_time
                        samples_taken += 1
                        print(f"✅ Sample Added! ({samples_taken}/{REQUIRED_SAMPLES})")
                        cv2.rectangle(display_frame, (0,0), (W,H), (0,255,0), 10)
                    else:
                        cv2.rectangle(display_frame, (0,0), (W,H), (0,255,255), 5)
                
                # UI Status
                cv2.putText(display_frame, f"Samples: {samples_taken}/{REQUIRED_SAMPLES}", (20, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(display_frame, "REC", (W - 100, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
                if not found:
                    cv2.putText(display_frame, "Show Board...", (20, 100), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                cv2.imshow("eCAL Calibration Tool", display_frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                if samples_taken >= REQUIRED_SAMPLES:
                    print("\nTarget samples reached! Processing...")
                    break

            except Exception as e:
                print(f"Error processing frame: {e}")

    if video_writer is not None:
        video_writer.release()
        print(f"Video saved to: {VIDEO_OUTPUT}")

    cv2.destroyAllWindows()
    ecal_core.finalize()

    # ------------------------------------------------------------
    # INTELLIGENT CALIBRATION (Iterative Error Reduction)
    # ------------------------------------------------------------
    if samples_taken > 10:
        print(f"\nStarting Calibration with {len(imgpoints)} samples...")
        
        while len(imgpoints) > 10:
            # Run Calibration
            ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
                objpoints, imgpoints, (W, H), None, None
            )
            
            print(f"Current RMSE: {ret:.4f} (using {len(imgpoints)} frames)")
            
            if ret < MAX_ERROR_THRESHOLD:
                print("✅ Target Accuracy Reached!")
                break

            # Calculate error per frame to find the outlier
            errors = []
            for i in range(len(objpoints)):
                imgpoints2, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
                error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
                errors.append(error)
            
            # Remove the worst frame
            max_error_idx = np.argmax(errors)
            print(f"   Removing worst frame (Error: {errors[max_error_idx]:.4f})")
            
            objpoints.pop(max_error_idx)
            imgpoints.pop(max_error_idx)

        print("-" * 40)
        print(f"FINAL RMSE: {ret:.4f}")
        print("-" * 40)
        print("Camera Matrix:\n", mtx)
        print("-" * 40)
        print("Distortion Coeffs:\n", dist)
        print("-" * 40)

        np.savez(SAVE_FILE, camera_matrix=mtx, dist_coeffs=dist)
        print(f"Saved data to: {SAVE_FILE}")

    else:
        print("❌ Not enough samples collected.")