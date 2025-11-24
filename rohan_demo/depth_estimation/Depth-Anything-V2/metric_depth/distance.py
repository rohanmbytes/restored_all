import cv2
import numpy as np
import os
import math

# --- CONFIGURATION ---
CAMERA_INDEX = 1
CALIB_FILE = "calibration_data.npz"
EXTRINSICS_FILE = "camera_extrinsics.npz"

# --- LOAD DATA ---
if not os.path.exists(CALIB_FILE) or not os.path.exists(EXTRINSICS_FILE):
    print("Error: Missing calibration files.")
    exit()

# Load Original Calibration
calib_data = np.load(CALIB_FILE)
mtx = calib_data['camera_matrix']
dist = calib_data['dist_coeffs']

# Load Extrinsics
ext_data = np.load(EXTRINSICS_FILE)
CAM_HEIGHT = ext_data['height']
CAM_PITCH_DEG = ext_data['pitch']
pitch_rad = math.radians(CAM_PITCH_DEG)

print(f"Original Center (cy): {mtx[1, 2]:.1f}")

# --- SETUP CAMERA & OPTIMIZE MATRIX ---
cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

ret, frame = cap.read()
if not ret: 
    print("Camera failed.")
    exit()

H, W = frame.shape[:2]
if W > 1000:
    # Match your calibration crop logic!
    frame = frame[0:1080, 0:1920] 
    H, W = frame.shape[:2]

# 1. Get the NEW Matrix (Alpha=0 to crop black edges)
new_mtx, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (W, H), 0, (W, H))

# 2. OVERWRITE MATH VARIABLES with NEW Matrix
# This is the Fix: We use the 'new_mtx' because we view the 'undistorted' frame
fx = new_mtx[0, 0]
fy = new_mtx[1, 1]
cx = new_mtx[0, 2]
cy = new_mtx[1, 2]  # <--- This has shifted!

print(f"New Opt. Center (cy): {cy:.1f}")
print("---------------------")

# Unpack ROI for cropping the displayed image
x_roi, y_roi, w_roi, h_roi = roi

def get_distance_to_pixel(u, v):
    """
    Calculates distance using the NEW Undistorted coordinates.
    Since 'v' comes from the cropped undistorted image, we must add y_roi 
    IF we were using the full uncropped undistorted image.
    
    However, 'new_mtx' usually corresponds to the full 'undistorted' image before ROI crop.
    So we need to check if we are displaying the ROI crop or the full undistorted frame.
    """
    
    # We will display the FULL undistorted image (without manual ROI crop) 
    # to keep coordinates simple and matching 'new_mtx'.
    
    # Standard IPM Formula
    theta_pixel = math.atan((cy - v) / fy)
    ray_angle = pitch_rad + theta_pixel

    if ray_angle >= 0:
        return float('inf')
    
    distance = CAM_HEIGHT / math.tan(-ray_angle)
    return distance

# Mouse Handler
click_point = None
calculated_dist = None

def mouse_handler(event, x, y, flags, param):
    global click_point, calculated_dist
    if event == cv2.EVENT_LBUTTONDOWN:
        click_point = (x, y)
        calculated_dist = get_distance_to_pixel(x, y)
        print(f"Pixel ({x}, {y}) -> {calculated_dist:.2f} m")

cv2.namedWindow('Distance Test')
cv2.setMouseCallback('Distance Test', mouse_handler)

print("Use 'q' to Quit. Click floor to measure.")

while True:
    ret, frame = cap.read()
    if not ret: break

    # Pre-process
    if frame.shape[1] > 1000:
        frame = frame[0:1080, 0:1920]

    # 3. UNDISTORT 
    # We use new_mtx here, so the resulting image matches our math variables
    frame_undistorted = cv2.undistort(frame, mtx, dist, None, new_mtx)
    
    # NOTE: We do NOT manually crop [y:y+h, x:x+w] here because 
    # 'new_mtx' corresponds to the generated uncropped canvas. 
    # If we crop, we break the (u,v) coordinate match.
    # The 'alpha=0' in getOptimalNewCameraMatrix already ensures 
    # valid pixels are maximized, but cv2.undistort outputs the full size.
    
    display_frame = frame_undistorted.copy()

    # Draw Horizon Line (Where distance = Infinity)
    # v_horizon is where ray_angle = 0  => theta_pixel = -pitch
    # tan(theta) = (cy - v)/fy  =>  v = cy - fy * tan(-pitch)
    v_horizon = int(cy - fy * math.tan(-pitch_rad))
    if 0 < v_horizon < H:
        cv2.line(display_frame, (0, v_horizon), (W, v_horizon), (0, 0, 255), 1)
        cv2.putText(display_frame, "HORIZON (Inf)", (10, v_horizon - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    # Draw Click
    if click_point:
        cv2.circle(display_frame, click_point, 5, (0, 255, 0), -1)
        if calculated_dist:
            label = f"{calculated_dist:.2f}m"
            cv2.putText(display_frame, label, (click_point[0]+10, click_point[1]), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow('Distance Test', display_frame)
    if cv2.waitKey(1) == ord('q'): break

cap.release()
cv2.destroyAllWindows()