import numpy as np
import cv2
import time
import open3d as o3d

def get_kitti_camera_matrix():
    """
    Returns the intrinsic camera matrix for the KITTI dataset.
    
    KITTI Camera Intrinsics:
    fx = 721.5377
    fy = 721.5377
    cx = 609.5593
    cy = 172.854
    """
    fx = 910
    fy = 910
    cx = 640
    cy = 360

    intrinsic_matrix = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0,  0,  1]
    ])

    return intrinsic_matrix , fx , fy , cx , cy

def depth_to_ply_with_color(depth_map, image, ply_file, fx=1000, fy=1000, cx=400, cy=400):
    """
    Converts a depth map and an associated image to a .ply file (point cloud with color).

    Args:
        depth_map (numpy.ndarray): 2D array of depth values.
        image (numpy.ndarray): 2D/3D array of RGB values (must align with depth_map).
        ply_file (str): Path to save the output .ply file.
        fx, fy (float): Focal lengths (optional, for real-world scaling).
        cx, cy (float): Principal points (optional, defaults to the center of the image).
    """
    # Image dimensions
    height, width = depth_map.shape
    # print(depth_map.shape)
    # Ensure the image dimensions match the depth map
    if image.shape[:2] != (height, width):
        raise ValueError("Image dimensions do not match depth map dimensions.")

    # Default intrinsic parameters if not provided
    if fx is None: fx = fy = max(width, height)  # Assuming square pixels
    if cx is None: cx = width / 2
    if cy is None: cy = height / 2

    # Generate pixel coordinates
    x_coords, y_coords = np.meshgrid(np.arange(width), np.arange(height))
    x_coords = x_coords.flatten()
    y_coords = y_coords.flatten()
    z_coords = depth_map.flatten()

    # Flatten and normalize RGB values
    rgb_values = image.reshape(-1, 3)

    # Filter out invalid depth values
    valid = z_coords > 0  # Exclude zero-depth pixels
    x_coords = x_coords[valid]
    y_coords = y_coords[valid]
    z_coords = z_coords[valid]
    rgb_values = rgb_values[valid]

    # Convert to 3D coordinates
    x_world = (x_coords - cx) * z_coords / fx
    y_world = (y_coords - cy) * z_coords / fy
    z_world = z_coords

    # Combine into a single array
   

# Example Usage
# Load a depth map (2D numpy array) and an image (e.g., RGB image aligned with depth map)
# depth_map = np.load("depth.npy")  # Replace with your depth map
# image = cv2.imread("test.png")  # Replace with your RGB image (aligned with depth map)
def resize_point(original_point, original_width, original_height, new_width, new_height):
    """
    Resizes the coordinates of a point based on the image resize factor.
    
    Args:
        original_point (list or tuple): The original point coordinates [x, y, w, h].
        original_width (int): The original image width.
        original_height (int): The original image height.
        new_width (int): The new image width.
        new_height (int): The new image height.
    
    Returns:
        list: The resized point [x', y', w', h'].
    """
    x, y, w, h = original_point
    
    # Calculate the resize factors
    width_factor = new_width / original_width
    height_factor = new_height / original_height
    
    # Resize the point coordinates
    x_resized = x * width_factor
    y_resized = y * height_factor
    w_resized = w * width_factor
    h_resized = h * height_factor
    
    return [x_resized, y_resized, w_resized, h_resized]

# Example usage
original_point = [156, 468, 417, 621]
original_width =1280
original_height = 720
new_width = 640
new_height = 192

points = resize_point(original_point, original_width, original_height, new_width, new_height)

# Convert BGR (OpenCV default) to RGB
# image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
# image = cv2.resize(image,(640,192))


# Generate the PLY file
def depth_to_ply_with_color_with_bbox(depth_map, image, bounding_box, ply_file, fx=1000, fy=1000, cx=400, cy=400):
    """
    Converts a depth map and an associated image to a .ply file (point cloud with color),
    considering only points inside the given bounding box.

    Args:
        depth_map (numpy.ndarray): 2D array of depth values.
        image (numpy.ndarray): 2D/3D array of RGB values (must align with depth_map).
        bounding_box (list or tuple): [x_min, y_min, x_max, y_max] defining the bounding box.
        ply_file (str): Path to save the output .ply file.
        fx, fy (float): Focal lengths (optional, for real-world scaling).
        cx, cy (float): Principal points (optional, defaults to the center of the image).
    """
    # Image dimensions
    height, width = depth_map.shape

    # Ensure the image dimensions match the depth map
    if image != None:
        if image.shape[:2] != (height, width):
            raise ValueError("Image dimensions do not match depth map dimensions.")

    # Default intrinsic parameters if not provided
    intrincs , fx ,fy , cx , cy = get_kitti_camera_matrix()
    if fx is None: fx = fy = max(width, height)  # Assuming square pixels
    if cx is None: cx = width / 2
    if cy is None: cy = height / 2

    # Extract bounding box coordinates
    x_min, y_min, x_max, y_max = map(int, bounding_box)

    # Ensure the bounding box is within image dimensions
    x_min = max(0, x_min)
    y_min = max(0, y_min)
    x_max = min(width, x_max)
    y_max = min(height, y_max)

    # Extract the bounding box region
    depth_map_bbox = depth_map[y_min:y_max, x_min:x_max]
    if image != None:
        image_bbox = image[y_min:y_max, x_min:x_max]

    # Generate pixel coordinates
    y_coords, x_coords = np.meshgrid(
        np.arange(y_min, y_max),
        np.arange(x_min, x_max),
        indexing="ij"
    )
    x_coords = x_coords.flatten()
    y_coords = y_coords.flatten()
    z_coords = depth_map_bbox.flatten()

    # Flatten and normalize RGB values
    # rgb_values = image_bbox.reshape(-1, 3)

    # Filter out invalid depth values
    valid = z_coords > 0  # Exclude zero-depth pixels
    x_coords = x_coords[valid]
    y_coords = y_coords[valid]
    z_coords = z_coords[valid]
    if image != None:
        rgb_values = rgb_values[valid]

    # Convert to 3D coordinates
    x_world = (x_coords - cx) * z_coords / fx
    y_world = (y_coords - cy) * z_coords / fy
    z_world = z_coords

    # Combine into a single array
    points = np.vstack((x_world, y_world, z_world)).T

    pcd = o3d.geometry.PointCloud()

    pcd = o3d.geometry.PointCloud()

    # Set the points of the PointCloud
    pcd.points = o3d.utility.Vector3dVector(points)

        # Convert the RGB values to float and normalize them (since Open3D expects [0, 1] range)
    # print("Shape of points:", points.shape)
    # print("Shape of rgb_values:", rgb_values.shape)

    # Ensure RGB values are in the [0, 1] range
    if image != None:
        rgb_values_normalized = rgb_values / 255.0

    # Debug: Check the range and shape of the normalized values
    # print("Normalized RGB values shape:", rgb_values_normalized.shape)
    # print("Min RGB values:", np.min(rgb_values_normalized, axis=0))
    # print("Max RGB values:", np.max(rgb_values_normalized, axis=0))

    # Set the colors of the PointCloud
    if image != None:
        pcd.colors = o3d.utility.Vector3dVector(rgb_values_normalized)

    return pcd


def depth_map_to_point_cloud_lanes(coordinates, depth_map, intrinsic_matrix=None, fx=None, fy=None, cx=None, cy=None):
    """
    Converts depth map and 2D image frame coordinates into 3D point clouds in the world frame.

    Parameters:
        coordinates (list of lists): List of [x, y], where x and y are arrays of pixel coordinates for each lane.
        depth_map (numpy array): Depth map of the scene.
        intrinsic_matrix (numpy array, optional): Camera intrinsic matrix (3x3) for projection.
        fx, fy (float, optional): Focal lengths in x and y directions. Defaults to max(width, height) if not provided.
        cx, cy (float, optional): Principal point coordinates. Defaults to the center of the image.

    Returns:
        list: A list of Open3D point clouds (Nx3 numpy arrays), one for each set of input coordinates.
    """
    height, width = depth_map.shape
    intrinsic_matrix , fx ,fy , cx , cy = get_kitti_camera_matrix()

    # Default intrinsic parameters if not provided
    if intrinsic_matrix is None:
        if fx is None: fx = fy = max(width, height)
        if cx is None: cx = width / 2
        if cy is None: cy = height / 2

        intrinsic_matrix = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ])

    # Invert the intrinsic matrix once for efficiency
    K_inv = np.linalg.inv(intrinsic_matrix)

    point_clouds = []

    for coord in coordinates:
        x, y = coord
        
        # Scale x and y coordinates based on your depth map resolution
        x = np.array(x)
        y = np.array(y)
        x = x * (640 / 1280)
        y = y * (192 / 720)
        scale_factor_x = 640 / 1280  # Float scaling factor
        scale_factor_y = (192 / 720)

        # Correct way to scale the elements
        # x = [xi * scale_factor_x for xi in x]
        # y = [yi * scale_factor_y for yi in y]
        if len(x) != len(y):
            raise ValueError("Mismatch in dimensions between x and y coordinates.")

        # Clip the coordinates to ensure they are within the bounds of the depth map
        x_clipped = np.clip(x.astype(int), 0, width - 1)
        y_clipped = np.clip(y.astype(int), 0, height - 1)

        # Create homogeneous pixel coordinates
        pixel_coords = np.stack((x_clipped, y_clipped, np.ones_like(x_clipped)), axis=-1).T  # Shape: (3, N)

        # Transform to camera coordinates
        camera_coords = K_inv @ pixel_coords  # Shape: (3, N)
        
        # Scale by depth (element-wise), using clipped coordinates
        camera_coords *= depth_map[y_clipped, x_clipped]  # Depth map values should be aligned with coordinates

        # Transpose to get Nx3 point cloud
        point_cloud = camera_coords.T

        # Store the point cloud for the current lane
        point_clouds.append(point_cloud)

    # Convert point clouds to Open3D format
    open3d_point_clouds = []
    for point_cloud in point_clouds:
        # Convert Nx3 numpy array to Open3D point cloud
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(point_cloud)
        open3d_point_clouds.append(pcd)

    return open3d_point_clouds
import numpy as np
import open3d as o3d

def process_points_to_point_cloud(points, depth_map, intrinsic_matrix=None, fx=None, fy=None, cx=None, cy=None):
    """
    Converts a list of 2D pixel coordinates and a depth map into a 3D point cloud.

    Parameters:
        points (numpy array): An Nx2 array of pixel coordinates ([x, y]).
        depth_map (numpy array): Depth map of the scene.
        intrinsic_matrix (numpy array, optional): Camera intrinsic matrix (3x3) for projection.
        fx, fy (float, optional): Focal lengths in x and y directions. Defaults to max(width, height) if not provided.
        cx, cy (float, optional): Principal point coordinates. Defaults to the center of the image.

    Returns:
        open3d.geometry.PointCloud: Open3D point cloud (Nx3 numpy array).
    """
    height, width = depth_map.shape
    intrinsic_matrix , fx ,fy , cx , cy = get_kitti_camera_matrix()
    # Set default intrinsic parameters if not provided
    if intrinsic_matrix is None:
        if fx is None: fx = fy = max(width, height)
        if cx is None: cx = width / 2
        if cy is None: cy = height / 2

        intrinsic_matrix = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ])

    # Invert the intrinsic matrix for efficiency
    K_inv = np.linalg.inv(intrinsic_matrix)

    # Separate x and y coordinates
    x, y = points[:, 0], points[:, 1]
    x_clipped = x * (640 / 1280)
    y_clipped = y * (192 / 720)
    x_clipped = x_clipped.astype(int)
    y_clipped = y_clipped.astype(int)
    if len(x) != len(y):
        raise ValueError("Mismatch in dimensions between x and y coordinates.")
    y_clipped = np.clip(y_clipped, 0, depth_map.shape[0] - 1)
    x_clipped = np.clip(x_clipped, 0, depth_map.shape[1] - 1)
    # Clip the coordinates to ensure they are within the depth map bounds
    # x_clipped = np.clip(x.astype(int), 0, width - 1)
    # y_clipped = np.clip(y.astype(int), 0, height - 1)

    # Create homogeneous pixel coordinates
    pixel_coords = np.stack((x_clipped, y_clipped, np.ones_like(x_clipped)), axis=-1).T  # Shape: (3, N)

    # Transform to camera coordinates
    camera_coords = K_inv @ pixel_coords  # Shape: (3, N)

    # Scale by depth (element-wise), using clipped coordinates
    depths = depth_map[y_clipped, x_clipped]  # Depth values aligned with coordinates
    camera_coords *= depths  # Broadcast scaling

    # Transpose to get Nx3 point cloud
    point_cloud = camera_coords.T

    # Convert Nx3 numpy array to Open3D point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(point_cloud)

    return pcd

# Example usage:
# points = np.array([[10, 15], [20, 25], [30, 35]])
# depth_map = np.random.rand(480, 640) * 10  # Random depth map for testing
# intrinsic_matrix = np.array([[525.0, 0.0, 319.5], [0.0, 525.0, 239.5], [0.0, 0.0, 1.0]])
# point_cloud = process_points_to_point_cloud(points, depth_map, intrinsic_matrix=intrinsic_matrix)
# print(f"Point Cloud: {np.asarray(point_cloud.points)}")
 

# # Example Usage
# # Load depth map and image
# depth_map = np.load("depth.npy")
# image = cv2.imread("test.png")
# bb = np.load("bb_boxes.npy")
# # Convert BGR to RGB
# image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
# i = 0
# for points in bb:
#     # Resize image and adjust depth map if necessary
#     image = cv2.resize(image, (640, 192))
    
# # Bounding box coordinates [x_min, y_min, x_max, y_max]
#     bounding_box = [points[0] * (640/1280), points[1]* (192/720), points[2]* (640/1280), points[3]* (192/720)]
#     # print(bounding_box)
#     output_file = str(i) + ".ply"
# # Generate the PLY file
#     # t1 = time.time()
#     depth_to_ply_with_color_with_bbox(depth_map, image, bounding_box, output_file)
#     # print("fps" , 1/(time.time() - t1))
#     i += 1

