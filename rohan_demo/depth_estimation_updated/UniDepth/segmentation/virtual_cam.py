import cv2
import time
from collections import deque
from ultralytics import YOLO

# Load your segmentation model
model = YOLO("best.pt")

# Virtual cam input
cap = cv2.VideoCapture("/dev/video10", cv2.CAP_V4L2)
if not cap.isOpened():
    raise RuntimeError("❌ Cannot open /dev/video10")

print("✅ Running full YOLO-Seg inference with masks & boxes")

fps_hist = deque(maxlen=30)
last_print = time.time()

while True:
    start = time.time()

    ret, frame = cap.read()
    if not ret:
        print("⚠️ Frame error / stream ended")
        break

    # Full YOLO Seg inference (masks + boxes)
    results = model(frame, verbose=False)
    annotated = results[0].plot()   # ✅ <-- this is the original YOLO segmentation visualization

    dt = time.time() - start
    fps = 1/dt if dt>0 else 0
    fps_hist.append(fps)
    smooth = sum(fps_hist)/len(fps_hist)

    # Add FPS text
    cv2.putText(annotated, f"{smooth:.2f} FPS", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

    cv2.imwrite("im.jpg", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    # log fps every second
    if time.time() - last_print > 1:
        print(f"FPS: {smooth:.2f}")
        last_print = time.time()

cap.release()
cv2.destroyAllWindows()
