import cv2
import numpy as np

# Video parameters
width, height = 1920, 1080  # Resolution
fps = 30                    # Frames per second
duration = 10               # Duration in seconds
output_filename = "white_noise.mp4"

# Define video writer with H.264 codec
fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # Use "XVID" for AVI
out = cv2.VideoWriter(output_filename, fourcc, fps, (width, height), False)

# Generate frames
num_frames = fps * duration
for _ in range(num_frames):
    frame = np.random.randint(0, 256, (height, width), dtype=np.uint8)  # Generate white noise frame
    out.write(frame)  # Write frame to video

# Release resources
out.release()
cv2.destroyAllWindows()

print(f"White noise video saved as {output_filename}")
