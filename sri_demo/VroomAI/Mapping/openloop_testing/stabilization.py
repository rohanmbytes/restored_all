import open3d as o3d
import numpy as np
import sys


def find_objects_in_point_cloud(ply_file, ransac_distance_threshold=0.01, voxel_size=0.02, cluster_tolerance=0.02, min_points=10, max_points=5000):
    """
    Load a PLY file, remove ground plane using RANSAC, and cluster objects.

    Args:
        ply_file (str): Path to the PLY file.
        ransac_distance_threshold (float): Distance threshold for RANSAC segmentation.
        voxel_size (float): Voxel size for downsampling.
        cluster_tolerance (float): Distance tolerance for clustering points.
        min_points (int): Minimum number of points per cluster.
        max_points (int): Maximum number of points per cluster.
    """
    # Load the PLY file
    pcd = o3d.io.read_point_cloud(ply_file)

    print("Original point cloud:")
    print(" - Number of points:", len(pcd.points))

    # Segment the ground plane using RANSAC
    print("Removing ground plane using RANSAC...")
    plane_model, inliers = pcd.segment_plane(
        distance_threshold=ransac_distance_threshold,
        ransac_n=3,
        num_iterations=1000,
    )
    ground_plane = pcd.select_by_index(inliers)
    remaining_cloud = pcd.select_by_index(inliers, invert=True)

    print(f"Plane model: {plane_model}")
    print(f"Number of points in ground plane: {len(ground_plane.points)}")
    print(f"Number of points in remaining cloud: {len(remaining_cloud.points)}")

    # Downsample the remaining point cloud
    print("Downsampling the remaining point cloud...")
    # downsampled_cloud = remaining_cloud.voxel_down_sample(voxel_size=voxel_size)

    # Cluster the remaining points
    print("Clustering objects in the point cloud...")
    labels = np.array(remaining_cloud.cluster_dbscan(
        eps=cluster_tolerance,
        min_points=min_points,
    ))

    max_label = labels.max()
    print(f"Found {max_label + 1} clusters.")

    # Assign unique colors to each cluster
    clusters = []
    for i in range(max_label + 1):
        cluster = remaining_cloud.select_by_index(np.where(labels == i)[0])
        color = np.random.rand(3)  # Random color for each cluster
        cluster.paint_uniform_color(color)
        clusters.append(cluster)
    clusters.append(remaining_cloud)
    # Visualize all clusters
    print("Visualizing clusters...")
    o3d.visualization.draw_geometries(
        clusters,
        window_name="Object Clusters",
        width=800,
        height=600,
    )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ply_viewer.py <path_to_ply_file>")
        sys.exit(1)

    ply_file = sys.argv[1]
    find_objects_in_point_cloud(ply_file)
