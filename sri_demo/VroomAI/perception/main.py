from ultralytics import YOLO
import cv2
import numpy as np
import torch
import os, sys
import ecal.core.core as ecal_core
from ecal.core.publisher import ProtoPublisher
import pickle
import pathlib as Path

sys.path.append(str(Path.Path(__file__).absolute().parent)+"/")
print("getting the path-------------------")
print(str(Path.Path(__file__).absolute().parent)+"/")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print("Base dir--- ",BASE_DIR)
sys.path.append(BASE_DIR)

print(sys.path)


import proto_messages.schemas.proto.data_pb2 as _data

ecal_core.initialize(sys.argv,"mask publisher")
pub_bb = ProtoPublisher("bounding_boxes", _data.Data)
pub_lanes = ProtoPublisher("lane_detection", _data.Data)
pub_segmentation = ProtoPublisher("free_space", _data.Data)
pub_depth = ProtoPublisher("depth", _data.Data)

# Load the YOLO model
model = YOLO("yolo11n-seg.pt")  # Load the segmentation model

# Open the video file
video_path = "/home/ubuntu/Nehal/VroomAI/VroomAI/perception/testcases/test.mp4"  # Replace with your video path
cap = cv2.VideoCapture(video_path)

# Get video properties for saving output
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Codec
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Define the output video writer
#out = cv2.VideoWriter('output_video.mp4', fourcc, fps, (width, height))


def find_lowest_point(mask):
    # Get the coordinates of all nonzero pixels (object pixels)
    y_coords, x_coords = np.where(mask > 0)

    if len(y_coords) == 0:  # If no mask is found
        return None

    # Find the index of the maximum y-coordinate
    max_y_index = np.argmax(y_coords)

    # Get the corresponding (x, y) coordinate
    lowest_point = (x_coords[max_y_index], y_coords[max_y_index])

    return lowest_point  # (x, y) format


# Process the video frame-by-frame
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break  # End of video

    # Run YOLO segmentation on the current frame
    cv2.imwrite("image.png",frame)
    results = model(frame)
    lowest_points=[]
    # Visualize the results on the frame


    # Assuming 'results' is the detection output
    masks = results[0].masks  # Get masks object

    if masks is not None:
        mask_tensors = masks.data  # Get mask tensor (N, H, W)
        num_masks, h, w = mask_tensors.shape

        # Create a white background image
        mask_image = np.ones((h, w, 3), dtype=np.uint8) * 255

        # Convert masks to a single binary mask
        combined_mask = np.zeros((h, w), dtype=np.uint8)

        for i in range(num_masks):
            mask_np = mask_tensors[i].cpu().numpy() if isinstance(mask_tensors, torch.Tensor) else mask_tensors[i]
            points = find_lowest_point(mask_np)
            if points is not None:
             lowest_points.append(points)

            combined_mask = np.maximum(combined_mask, (mask_np * 255).astype(np.uint8))



        #print(lowest_points,"Successfully sent bounding boxes")
        bb_bytes = pickle.dumps(np.array(lowest_points))

        bb_proto = _data.Data()
        bb_proto.data = bb_bytes
        pub_bb.send(bb_proto)
        #print(lowest_point,"Successfully sent bounding boxes")

        # Apply mask to white image (convert single channel to 3-channel)
        mask_image[combined_mask > 0] = [0, 0, 0]  # Black color for masks

        for point in lowest_points:
            cv2.circle(mask_image, point, 5, (0, 0, 255), -1)  # Red dots for lowest points


        # Resize to original image shape
        mask_resized = cv2.resize(mask_image, (results[0].orig_shape[1], results[0].orig_shape[0]))

        # Display using OpenCV
        save_path = "masked_image.jpg"
        #out.write(mask_resized)
        cv2.imwrite(save_path, mask_resized)
        print(f"Mask image saved at {save_path}")


    else:
        print("No masks detected.")

# Release resources
cap.release()
#out.release()
# cv2.destroyAllWindows()
