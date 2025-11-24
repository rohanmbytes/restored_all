import numpy as np


class LaneAssit():
    def __init__(self):
        self.lanes = []

    def parse_lane_data(self,lane_data):
        """
        Parses the structured lane data and extracts lane points.
        
        Parameters:
        lane_data (list): Raw lane data structured as [[[Lane] [...]]]
        
        Returns:
        list of np.array: Extracted lane coordinates as numpy arrays.
        """
        lanes = []
        if lane_data:
            for lane in lane_data:
                if isinstance(lane, list):
                    lanes.append(np.array(lane))
            return lanes
        else:
            return []
    
    def check_lane_alert(self,position, lanes, threshold=0.05):
        """
        Check if a given position is close to any lane.
        
        Parameters:
        position (tuple): (x, y) coordinates of the object.
        lane_data (list): Structured lane data.
        threshold (float): Distance threshold for proximity alert.
        
        Returns:
        bool: True if close to any lane, False otherwise.
        """
        x, y = position
        
        for lane in lanes:
            # print("******",lane)
            if len(lane) > 0:
                if isinstance(lane, list):
                    distances = np.linalg.norm(lane - np.array([x, y]), axis=1)
                    # print("Lane Assit Checking")
                    if np.any(distances < threshold):
                        return True  # Alert triggered
        
        return False

# Example structured lane data (simplified representation)

