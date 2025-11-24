# import open3d as o3d
import numpy as np
import argparse
import matplotlib.pyplot as plt
import time
import cv2

import pathlib as Path
import pickle
import os, sys

# from perception.depth.Rtmonodepth.depth import DepthPredictor



class BlindSpotDetection:
    """
    A class to store 3D bounding box points and check for proximity alerts
    on the left or right side within a certain distance.
    """
    
    def __init__(self):
        # This list will hold dictionaries of detected objects with 3D coords
        self.bbox_3d_points = []
        self.x_threshold = 0.2
        self.z_threshold = 3

    def check_proximity_alert(self, points):
        """
        Check if objects are outside ±x_threshold in the x-axis
        and within y_threshold in the y-axis.
        Determine if they are on the left, right, or both sides.

        Args:
            points (list of lists): List of points [[x, y], [x1, y1], ...]

        Returns:
            dict: Alert message and direction information with the format:
                {
                    "alert": <str>,
                    "side": <"left" | "right" | "both" | "none">
                }
        """
        left = False
        right = False

        # Iterate through each (X, Y) coordinate
        for x, y in points:
            # print("ptts", x, " ",y )
            # Check if |X| > x_threshold and Y < y_threshold
            if  x > self.x_threshold - 50 and x < self.x_threshold + 50 and y < self.z_threshold:
                if x > 0:
                    right = True
                else:
                    left = True
       
        # Decide what message/direction to return
        if left and right:
            return {"alert": "Objects detected on both sides!", "side": "both"}
        elif left:
            return {"alert": "Object detected on the left!", "side": "left"}
        elif right:
            return {"alert": "Object detected on the right!", "side": "right"}
        else:
            return None