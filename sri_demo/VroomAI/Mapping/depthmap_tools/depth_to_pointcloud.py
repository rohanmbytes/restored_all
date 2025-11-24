import numpy as np
import cv2
import open3d as o3d

def depth_to_pointcloud(depth_image, fx, fy, cx, cy, scale=1.0):
    """
    Convert a depth image to a 3D point cloud.

    Parameters:
        depth_image (np.array): Depth image (2D array).
        fx (float): Focal length in x direction.
        fy (float): Focal length in y direction.
        cx (float): Principal point x-coordinate.
        cy (float): Principal point y-coordinate.
        scale (float): Scaling factor for depth values.

    Returns:
        np.array: Nx3 array of 3D points.
    """
    height, width = depth_image.shape
    x_indices, y_indices = np.meshgrid(np.arange(width), np.arange(height))

    # Convert depth values to metric units
    z = depth_image.astype(np.float32) * scale

    # Compute 3D coordinates
    x = (x_indices - cx) * z / fx
    y = (y_indices - cy) * z / fy

    # Stack into a Nx3 point cloud
    points = np.stack((x, y, z), axis=-1).reshape(-1, 3)

    # Filter out points with no depth data (e.g., zero depth)
    points = points[z.flatten() > 0]

    return points

def save_pointcloud_to_ply(points, output_path):
    """
    Save a point cloud to a PLY file.

    Parameters:
        points (np.array): Nx3 array of 3D points.
        output_path (str): Path to save the PLY file.
    """
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    o3d.io.write_point_cloud(output_path, pcd)
    print(f"Point cloud saved to {output_path}")

def main():
    # Path to your depth image
    depth_image_path = "path_to_depth_image.png"  # Update with your file path
    output_ply_path = "output_pointcloud.ply"

    # Camera intrinsic parameters (example values; replace with your camera's calibration)
    fx = 525.0  # Focal length x
    fy = 525.0  # Focal length y
    cx = 319.5  # Principal point x
    cy = 239.5  # Principal point y
    scale = 0.001  # Depth values scale (e.g., convert mm to meters)

    # Load depth image
    depth_image = cv2.imread(depth_image_path, cv2.IMREAD_UNCHANGED)
    if depth_image is None:
        print("Error: Could not load depth image.")
        return

    print("Converting depth image to point cloud...")
    points = depth_to_pointcloud(depth_image, fx, fy, cx, cy, scale)

    print("Saving point cloud to PLY...")
    save_pointcloud_to_ply(points, output_ply_path)

    print("Done!")

if __name__ == "__main__":
    main()
