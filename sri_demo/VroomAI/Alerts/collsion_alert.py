import numpy as np

class CollisionAlert:
    """
    A class to check if any object is within a 2-meter radius
    using 3D bounding box coordinates.
    """
    
    def __init__(self):
        self.bbox_3d_points = []  # List to hold detected object coordinates
        self.range_threshold = 1.7  # Detection range in meters
        self.range_threshold_kp =  5 # should be speed * time
    def bbox_intersects_circle(self,pred, circle_x=((1920//4)/2), circle_y=(1080//4), radius=20):
        """
        Returns True if the axis-aligned bounding box (cx,cy,w,h) intersects
        the circle of given radius centered at (circle_x, circle_y).
        Intersection occurs if the distance from the circle center to the
        bounding box is < radius.
        """
        # print(pred)
        track_id, cx, cy, w, h = pred
        left   = cx - w/2
        right  = cx + w/2
        top    = cy - h/2
        bottom = cy + h/2
        
        # Clamp the circle center to find the closest point on the box
        closest_x = max(left, min(circle_x, right))
        closest_y = max(top,  min(circle_y, bottom))
        
        # Distance from circle center to that closest point
        dist_x = closest_x - circle_x
        dist_y = closest_y - circle_y
        dist   = np.sqrt(dist_x**2 + dist_y**2)
        # print(dist)
        return dist < radius
    def keep_alert(self, points):
        """
        Check if any object is within the specified range threshold (2m).
        """
        print(points)
        for x, y in points:
            if -5 <= x <= 5:
                distance = np.sqrt(x**2 + y**2)  # Euclidean distance
                if distance > self.range_threshold_kp:
                    return {"alert": "Object detected within 2 meters!", "status": "object detected"}

            return {"alert": "No object within critical range.", "status": "clear"}
        
    def check_collision_alert(self, points,tresh=1.7):
        """
        Check if any object is within the specified range threshold (2m).

        Returns:
            dict: Alert message and detection status.
                {
                    "alert": <str>,
                    "status": <"object detected" | "no objects nearby">
                }
        """
        for x, y in points:
            distance = np.sqrt(x**2 + y**2)  # Euclidean distance
            print(distance)
            if distance < tresh:
                
                return {
                        "alert": f"Object detected within {self.range_threshold} meters!",
                        "status": "object detected"
                        }


        return None