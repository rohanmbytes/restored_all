import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt

def load_point_cloud(file_path):
    """
    Load the point cloud from a file.
    Supported formats: .ply, .pcd, .xyz, etc.
    """
    pcd = o3d.io.read_point_cloud(file_path)
    print("Point cloud loaded with {} points.".format(len(pcd.points)))
    return pcd

def preprocess_point_cloud(pcd, voxel_size=0.05):
    """
    Downsample and filter the point cloud for faster processing.
    """
    print("Downsampling the point cloud...")
    down_pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
    return down_pcd

def segment_plane(pcd, distance_threshold=0.02, ransac_n=3, num_iterations=1000):
    """
    Segment the dominant plane to isolate objects.
    """
    print("Segmenting plane...")
    plane_model, inliers = pcd.segment_plane(distance_threshold=distance_threshold,
                                             ransac_n=ransac_n,
                                             num_iterations=num_iterations)
    [a, b, c, d] = plane_model
    print(f"Plane equation: {a:.2f}x + {b:.2f}y + {c:.2f}z + {d:.2f} = 0")
    inlier_cloud = pcd.select_by_index(inliers)
    outlier_cloud = pcd.select_by_index(inliers, invert=True)
    return inlier_cloud, outlier_cloud

def estimate_orientation(cloud):
    """
    Estimate the orientation of objects using PCA.
    """
    print("Estimating orientation...")
    points = np.asarray(cloud.points)
    mean = np.mean(points, axis=0)
    centered_points = points - mean

    # Perform PCA
    cov_matrix = np.cov(centered_points.T)
    eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)

    # Sort eigenvectors by eigenvalues
    sorted_indices = np.argsort(eigenvalues)[::-1]
    principal_axes = eigenvectors[:, sorted_indices]

    print("Principal axes (columns):\n", principal_axes)
    print("Orientation estimated.")
    return principal_axes

def visualize(pcd, principal_axes=None, mean=None):
    """
    Visualize the point cloud and the orientation.
    """
    print("Visualizing the point cloud...")
    o3d.visualization.draw_geometries([pcd])
    
    if principal_axes is not None and mean is not None:
        # Optionally overlay orientation axes on the plot.
        axes = o3d.geometry.TriangleMesh.create_coordinate_frame()
        axes.scale(0.5, mean)
        axes.translate(mean)
        o3d.visualization.draw_geometries([pcd, axes])

if __name__ == "__main__":
    # Load point cloud
    file_path = "path_to_your_point_cloud.ply"  # Update with your file path
    point_cloud = load_point_cloud(file_path)

    # Preprocess
    downsampled_pcd = preprocess_point_cloud(point_cloud)

    # Segment ground plane
    ground_plane, objects = segment_plane(downsampled_pcd)

    # Estimate orientation for objects
    principal_axes = estimate_orientation(objects)

    # Visualize results
    visualize(objects, principal_axes, np.mean(np.asarray(objects.points), axis=0))
