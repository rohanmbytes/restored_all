import cv2
from ultralytics import YOLO

# Load YOLOv8 model
model = YOLO("yolov8n.pt")  # Use a suitable YOLOv8 model

# Load video
video_path = "/home/ubuntu/Nehal/VroomAI/VroomAI/perception/testcases/test.mp4"  # Change to your video file path
cap = cv2.VideoCapture(video_path)

# Get video properties
frame_width = int(cap.get(3))
frame_height = int(cap.get(4))
fps = int(cap.get(cv2.CAP_PROP_FPS))

# Save output (optional)
output_video = cv2.VideoWriter("tracked_output.mp4", cv2.VideoWriter_fourcc(*'mp4v'), fps, (frame_width, frame_height))

# Process video frame by frame
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break  # Exit if video ends

    # Run tracking on the current frame
    results = model.track(frame, persist=True, classes=[2, 3, 5, 7], tracker="bytetrack.yaml")

    # Draw bounding boxes and track IDs on the frame
    if results[0].boxes is not None:
        for i, box in enumerate(results[0].boxes.xyxy.cpu().numpy()):
            x1, y1, x2, y2 = map(int, box)  # Convert to integer coordinates
            track_id = results[0].boxes.id.cpu().numpy()[i] if results[0].boxes.id is not None else None
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Draw Track ID
            if track_id is not None:
                cv2.putText(frame, f"ID: {int(track_id)}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Show frame
    # cv2.imshow("Tracking", frame)

    # Save frame to video (optional)
    output_video.write(frame)

    # Press 'q' to stop
    # if cv2.waitKey(1) & 0xFF == ord('q'):
    #     break

# Cleanup
cap.release()
output_video.release()
cv2.destroyAllWindows()
