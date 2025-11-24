import numpy as np
import yaml

def load_homography_from_yaml(file_path):
    """
    Loads the homography matrix from a YAML file.

    Parameters:
        file_path (str): The path to the YAML file.

    Returns:
        numpy.ndarray: The 3x3 homography matrix.
    """
    with open(file_path, 'r') as file:
        data = yaml.safe_load(file)
    # Assume that the homography matrix is stored under the key "homography"
    H = np.array(data["homography"])
    return H

def apply_homography_to_point(point, H):
    """
    Applies a homography transformation to a single 2D point.

    Parameters:
        point (array-like): A point represented as [x, y].
        H (numpy.ndarray): A 3x3 homography matrix.

    Returns:
        numpy.ndarray: The transformed point as [x', y'].
    """
    # Convert the point to homogeneous coordinates
    homogeneous_point = np.array([point[0], point[1], 1])  # shape: (3,)

    # Apply the homography transformation
    transformed_homogeneous = H.dot(homogeneous_point)  # shape: (3,)

    # Convert back to Cartesian coordinates
    w = transformed_homogeneous[2]
    transformed_point = transformed_homogeneous[:2] / w

    return transformed_point



