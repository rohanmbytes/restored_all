import cv2
import numpy as np
import os

# --- CONFIGURATION ---
VIDEO_FILE = "calibration_video.avi"
SQUARE_SIZE = 0.025         # 2.5 cm
MIN_BLUR_THRESHOLD = 50.0   # Lowered slightly to ensure we get enough frames
SAMPLE_INTERVAL = 10        # Check every 10th frame
MAX_ERROR_THRESHOLD = 1.0   # Target RMSE
SAVE_FILE = "calibration_data.npz"

CANDIDATE_PATTERNS = [(8, 6), (9, 6), (7, 5), (6, 5)]

if not os.path.exists(VIDEO_FILE):
    print(f"Error: {VIDEO_FILE} not found.")
    exit()

cap = cv2.VideoCapture(VIDEO_FILE)
pattern_size = None
objpoints = [] 
imgpoints = []
frames_for_debug = []

print("Scanning video for valid frames...")

frame_idx = 0
while True:
    ret, frame = cap.read()
    if not ret: break
    frame_idx += 1
    
    if frame_idx % SAMPLE_INTERVAL != 0: continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Blur Check
    score = cv2.Laplacian(gray, cv2.CV_64F).var()
    if score < MIN_BLUR_THRESHOLD: continue

    # Auto-detect pattern on first find
    if pattern_size is None:
        for p in CANDIDATE_PATTERNS:
            found, _ = cv2.findChessboardCorners(gray, p, None)
            if found:
                pattern_size = p
                print(f"✔ Locked Pattern: {pattern_size}")
                # Create standard object points
                objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
                objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
                objp = objp * SQUARE_SIZE
                break
    
    if pattern_size is None: continue

    # Find corners
    ret, corners = cv2.findChessboardCorners(gray, pattern_size, None)
    if ret:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        
        imgpoints.append(corners2)
        objpoints.append(objp)
        frames_for_debug.append(gray)
        print(f"Frame {frame_idx}: Added (Blur Score: {score:.0f})")

cap.release()

if len(imgpoints) < 10:
    print("❌ Not enough good frames found.")
    exit()

print(f"\nRunning Calibration on {len(imgpoints)} frames...")

# --- ITERATIVE CALIBRATION (THE FIX) ---
# We loop: Calibrate -> Remove worst frame -> Repeat
while len(imgpoints) > 10:
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, frames_for_debug[0].shape[::-1], None, None
    )
    
    print(f"Current RMSE: {ret:.4f} (on {len(imgpoints)} frames)")
    
    if ret < MAX_ERROR_THRESHOLD:
        print("✅ Target Accuracy Reached!")
        break

    # Calculate reprojection error PER FRAME to find the bad ones
    errors = []
    for i in range(len(objpoints)):
        imgpoints2, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
        error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
        errors.append(error)
    
    # Identify the SINGLE worst frame
    max_error_idx = np.argmax(errors)
    print(f"   Removing worst frame (Error: {errors[max_error_idx]:.4f})")
    
    # Remove it
    objpoints.pop(max_error_idx)
    imgpoints.pop(max_error_idx)
    frames_for_debug.pop(max_error_idx)

# --- FINAL SAVE ---
print("\n" + "="*40)
print(f"FINAL RMSE: {ret:.4f}")
print("="*40)
print("Matrix:\n", mtx)
print("Dist:\n", dist)

np.savez(SAVE_FILE, camera_matrix=mtx, dist_coeffs=dist)
print(f"Saved to {SAVE_FILE}")