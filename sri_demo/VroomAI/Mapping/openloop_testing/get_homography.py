import cv2
import numpy as np

# Global variables
src_points = []
dst_points = []
counter = 0
selection_stage = 0  # 0 for source points, 1 for destination points

def mouse_callback(event, x, y, flags, param):
    global src_points, dst_points, counter, selection_stage

    if event == cv2.EVENT_LBUTTONDOWN:
        if selection_stage == 0 and counter < 4:
            src_points.append((x, y))
            counter += 1
            print(f"Source Point {counter}: ({x}, {y})")
        elif selection_stage == 1 and counter < 4:
            dst_points.append((x, y))
            counter += 1
            print(f"Destination Point {counter}: ({x}, {y})")

def main():
    global src_points, dst_points, counter, selection_stage

    # Load the image
    image = cv2.imread('/home/nehal/BytesMAP/utils/data_semantics/testing/image_2/000004_10.png')
    if image is None:
        print("Error: Could not open or find the image.")
        return
    image= cv2.resize(image,(1280,720))
    cv2.namedWindow('Select Points')
    cv2.setMouseCallback('Select Points', mouse_callback)

    # Select source points
    while True:
        temp_image = image.copy()

        for point in src_points:
            cv2.circle(temp_image, point, 5, (0, 0, 255), -1)

        cv2.imshow('Select Points', temp_image)

        if counter == 4:
            break

        if cv2.waitKey(20) & 0xFF == 27:
            return  # Exit if ESC is pressed

    # Reset for destination points selection
    counter = 0
    selection_stage = 1

    print("Select 4 destination points")

    while True:
        temp_image = image.copy()

        for point in dst_points:
            cv2.circle(temp_image, point, 5, (0, 255, 0), -1)

        cv2.imshow('Select Points', temp_image)

        if counter == 4:
            break

        if cv2.waitKey(20) & 0xFF == 27:
            return  # Exit if ESC is pressed

    cv2.destroyAllWindows()
    
    # Convert points to numpy arrays
    src = np.array(src_points, dtype='float32')
    dst = np.array(dst_points, dtype='float32')

    # Compute the perspective transform matrix and apply it
    M = cv2.getPerspectiveTransform(src, dst)
    print(M)
    warped = cv2.warpPerspective(image, M, (image.shape[1], image.shape[0]))

    # Display the original and warped images
    cv2.imshow("Original Image", image)
    cv2.imshow("Warped Image", warped)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()