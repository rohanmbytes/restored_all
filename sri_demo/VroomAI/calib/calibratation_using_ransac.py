import numpy as np
import cv2

def compute_homography_ransac(src_points, dst_points, ransac_thresh=3.0, confidence=0.99, max_iters=2000):
    """
    Computes a robust homography matrix using RANSAC.
    
    Parameters:
        src_points (array-like): List or array of source points (N x 2).
        dst_points (array-like): List or array of destination points (N x 2).
        ransac_thresh (float): Maximum allowed reprojection error to treat a point pair as an inlier.
        confidence (float): The confidence level, between 0 and 1, that the estimated matrix is correct.
        max_iters (int): The maximum number of RANSAC iterations.
    
    Returns:
        H (numpy.ndarray): The estimated 3x3 homography matrix.
        mask (numpy.ndarray): A mask (N x 1) indicating which correspondences are inliers.
    """
    src_points = np.array(src_points, dtype=np.float32)
    dst_points = np.array(dst_points, dtype=np.float32)
    
    # Compute the homography using RANSAC.
    H, mask = cv2.findHomography(src_points, dst_points, cv2.RANSAC, ransac_thresh, confidence=confidence, maxIters=max_iters)
    return H, mask

if __name__ == '__main__':
    # Example: 10 source points (you can replace these with your own data)
    src_points = [
        [0, 0],
        [1, 0],
        [1, 1],
        [0, 1],
        [0.5, 0.2],
        [0.2, 0.8],
        [0.7, 0.3],
        [0.3, 0.7],
        [0.9, 0.9],
        [0.1, 0.1]
    ]
    
    # Example: Corresponding destination points with some noise or outliers
    dst_points = [
        [0.1, -0.1],
        [1.1,  0.0],
        [1.0,  1.2],
        [0.1,  1.1],
        [0.6, 0.3],
        [0.3, 1.0],
        [0.8, 0.4],
        [0.4, 0.9],
        [1.0, 1.1],
        [0.2, 0.0]
    ]
    
    # Compute the homography matrix robustly using RANSAC.
    H, mask = compute_homography_ransac(src_points, dst_points, ransac_thresh=3.0, confidence=0.99)
    
    print("Computed Homography Matrix:")
    print(H)
    print("\nInliers Mask (1 indicates an inlier):")
    print(mask.ravel())
