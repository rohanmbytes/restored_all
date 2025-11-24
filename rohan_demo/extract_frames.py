import cv2
import os

# --- Configuration ---
VIDEO_PATH = '/home/bytes/rohan_demo/Driving_Dataset.mp4'
FRAME_NUMBER_TO_EXTRACT = 1000
OUTPUT_FILENAME = f'frame_{FRAME_NUMBER_TO_EXTRACT:04d}.jpg' # e.g., frame_1000.jpg
# ---------------------

def extract_specific_frame(video_path, frame_number, output_file):
    """
    Extracts a specific frame number from a video file and saves it as an image.
    """
    # 1. Open the video file
    cap = cv2.VideoCapture(video_path)
    
    # Check if video opened successfully
    if not cap.isOpened():
        print(f"❌ Error: Could not open video file at {video_path}")
        return

    # 2. Set the frame position
    # Frame indices start from 0, so the 1000th frame is at index 999.
    target_index = frame_number - 1
    
    # Check if the requested frame is within the video bounds (optional but good practice)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if target_index < 0 or target_index >= total_frames:
        print(f"⚠️ Warning: Frame index {target_index} is out of bounds.")
        print(f"Total frames in video: {total_frames}. Cannot proceed.")
        cap.release()
        return

    print(f"Attempting to seek to frame index: {target_index} (Frame number: {frame_number})...")
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_index)

    # 3. Read the frame
    # 'ret' is a boolean indicating success, 'frame' is the image data (NumPy array)
    ret, frame = cap.read()

    # 4. Save the frame
    if ret:
        cv2.imwrite(output_file, frame)
        print(f"✅ Success: Frame {frame_number} saved as '{output_file}'")
    else:
        print(f"❌ Error: Failed to read frame {frame_number}. Check video integrity.")

    # 5. Release the VideoCapture object
    cap.release()

if __name__ == "__main__":
    extract_specific_frame(VIDEO_PATH, FRAME_NUMBER_TO_EXTRACT, OUTPUT_FILENAME)