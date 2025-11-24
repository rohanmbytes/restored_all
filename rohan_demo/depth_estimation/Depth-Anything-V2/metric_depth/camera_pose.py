import sys
import time
import cv2
import cv2.aruco as aruco
import numpy as np
import os
import math

# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------
CAMERA_INDEX = 1         # Try 0 or 2 if this doesn't work
CALIB_FILE = "calibration_data.npz"
EXTRINSICS_FILE = "camera_extrinsics.npz" 
MARKER_SIZE = 0.35       # 35cm in Meters

# Capture Settings
AUTO_CAPTURE_DELAY = 1.0 # Seconds between samples (prevents duplicate frames)

# ------------------------------------------------------------
# LOAD CALIBRATION
# ------------------------------------------------------------
if not os.path.exists(CALIB_FILE):
    print(f"Error: {CALIB_FILE} not found. Run calibration first.")
    sys.exit(1)

data = np.load(CALIB_FILE)
camera_matrix = data['camera_matrix']
dist_coeffs = data['dist_coeffs']
print(f"Loaded Calibration: fx={camera_matrix[0][0]:.1f}")

# --- DICTIONARY SELECTOR ---
DICT_NAMES = {
    "4x4_50": aruco.DICT_4X4_50,
    "4x4_100": aruco.DICT_4X4_100,
    "5x5_100": aruco.DICT_5X5_100,
    "6x6_250": aruco.DICT_6X6_250,
    "ORIGINAL": aruco.DICT_ARUCO_ORIGINAL
}
dict_keys = list(DICT_NAMES.keys())
current_dict_idx = 0 
show_rejected = True 

measured_heights = []
measured_pitches = []

# Helper Functions
def my_estimatePoseSingleMarkers(corners, marker_size, mtx, dist):
    marker_points = np.array([
        [-marker_size / 2, marker_size / 2, 0],
        [marker_size / 2, marker_size / 2, 0],
        [marker_size / 2, -marker_size / 2, 0],
        [-marker_size / 2, -marker_size / 2, 0]
    ], dtype=np.float32)
    rvecs, tvecs = [], []
    for c in corners:
        _, rvec, tvec = cv2.solvePnP(marker_points, c, mtx, dist, False, cv2.SOLVEPNP_IPPE_SQUARE)
        rvecs.append(rvec)
        tvecs.append(tvec)
    return rvecs, tvecs

def calculate_robust_pitch(rvec):
    rmat, _ = cv2.Rodrigues(rvec)
    floor_normal_cam = rmat[:, 2] 
    cos_theta = floor_normal_cam[2]
    cos_theta = max(min(cos_theta, 1.0), -1.0)
    theta_rad = math.acos(cos_theta)
    theta_deg = math.degrees(theta_rad)
    return 90 - theta_deg

# ------------------------------------------------------------
# MAIN LOOP
# ------------------------------------------------------------
cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

if not cap.isOpened():
    print(f"❌ Error: Could not open Camera {CAMERA_INDEX}.")
    sys.exit(1)

print("\n--- INFINITE POSE MEASUREMENT ---")
print(f"Camera Index: {CAMERA_INDEX}")
print("Mode:         Auto-Capture (Every 1s)")
print("Stop:         Press 'q' to finish and save")

last_capture_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret: break

    # 1. PRE-PROCESSING (Crop/Flip)
    H_raw, W_raw = frame.shape[:2]
    if W_raw > 1000: 
        frame = frame[0:1080, 0:1920]
    
    # frame = cv2.flip(frame, 1) # Uncomment if needed

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # ArUco Logic
    current_name = dict_keys[current_dict_idx]
    aruco_dict = aruco.getPredefinedDictionary(DICT_NAMES[current_name])
    parameters = aruco.DetectorParameters()

    if hasattr(aruco, "ArucoDetector"):
        detector = aruco.ArucoDetector(aruco_dict, parameters)
        corners, ids, rejected = detector.detectMarkers(gray)
    else:
        corners, ids, rejected = aruco.detectMarkers(gray, aruco_dict, parameters=parameters)

    # UI Setup
    display_frame = frame.copy()
    
    # Check for Markers
    if ids is not None:
        aruco.drawDetectedMarkers(display_frame, corners, ids, borderColor=(0, 255, 0))
        
        # Estimate Pose
        if hasattr(aruco, "estimatePoseSingleMarkers"):
            rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(corners, MARKER_SIZE, camera_matrix, dist_coeffs)
        else:
            rvecs, tvecs = my_estimatePoseSingleMarkers(corners, MARKER_SIZE, camera_matrix, dist_coeffs)

        # Draw Axis for the first marker
        if hasattr(cv2, "drawFrameAxes"):
            cv2.drawFrameAxes(display_frame, camera_matrix, dist_coeffs, rvecs[0], tvecs[0], 0.15)
        else:
            aruco.drawAxis(display_frame, camera_matrix, dist_coeffs, rvecs[0], tvecs[0], 0.15)

        rvec, tvec = rvecs[0], tvecs[0]
        if rvec.shape == (1, 1, 3): rvec = rvec.reshape(3, 1)
        if tvec.shape == (1, 1, 3): tvec = tvec.reshape(3, 1)

        rmat, _ = cv2.Rodrigues(rvec)
        cam_pos_world = -np.matrix(rmat).T * np.matrix(tvec)
        cam_z = cam_pos_world[2, 0]
        pitch_deg = calculate_robust_pitch(rvec)

        # --- AUTO CAPTURE LOGIC ---
        curr_time = time.time()
        if (curr_time - last_capture_time) > AUTO_CAPTURE_DELAY:
            measured_heights.append(cam_z)
            measured_pitches.append(pitch_deg)
            last_capture_time = curr_time
            print(f"✅ Captured! (Total: {len(measured_heights)}) H:{cam_z:.2f}m P:{pitch_deg:.1f}")
            
            # Flash Green Screen
            cv2.rectangle(display_frame, (0,0), (frame.shape[1], frame.shape[0]), (0,255,0), 20)
        
        # Live Stats on Screen
        cv2.putText(display_frame, f"H: {cam_z:.2f}m", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(display_frame, f"P: {pitch_deg:.1f} deg", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    # General UI
    cv2.putText(display_frame, f"Samples Collected: {len(measured_heights)}", (10, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(display_frame, "Press 'q' to Save & Quit", (10, H_raw - 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow('Infinite Pose Measurement', display_frame)
    
    # Exit conditions
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# --- SAVE FINAL RESULTS ---
if len(measured_heights) > 0:
    final_height = np.mean(measured_heights)
    final_pitch = np.mean(measured_pitches)
    
    print("\n" + "="*40)
    print(f"FINAL RESULT ({len(measured_heights)} samples)")
    print("="*40)
    print(f"Height: {final_height:.4f} meters")
    print(f"Pitch:  {final_pitch:.4f} degrees")
    
    np.savez(EXTRINSICS_FILE, height=final_height, pitch=final_pitch)
    print(f"Saved to {EXTRINSICS_FILE}")
else:
    print("No samples saved. (Try checking dictionary or lighting)")