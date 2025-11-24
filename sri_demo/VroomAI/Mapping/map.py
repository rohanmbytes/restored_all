import open3d as o3d
import numpy as np
import argparse
import matplotlib.pyplot as plt
import time
import cv2
from depthmap_tools import npy_to_ply
import ecal.core.core as ecal_core
from ecal.core.subscriber import ProtoSubscriber
import pathlib as Path
import pickle
import os, sys
print("imports are done")


sys.path.append(str(Path.Path(__file__).absolute().parent)+"/")
print("getting the path-------------------")
print(str(Path.Path(__file__).absolute().parent)+"/")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print("Base dir--- ",BASE_DIR)
sys.path.append(BASE_DIR)

print(sys.path)

import proto_messages.schemas.proto.data_pb2 as _data

canvas_width = 800
canvas_height = 800


def homo_graphy(objects, free, lanes, depth):
    # Initialize two blank images for transformed and non-transformed views
    transformed_image = np.ones((720, 1280, 3), dtype=np.float32)
    not_transformed_image = np.ones((720, 1280, 3), dtype=np.float32)

    # Define the height and width of the images
    height, width = 720, 1280

    # Homography matrix for perspective transformation
    H = [[-1.15327572e+00, -2.00632248e+00,  1.15588955e+03],
         [-3.84591236e-01, -3.13239799e+00,  1.36134408e+03],
         [-5.42854758e-04, -3.10839232e-03,  1.00000000e+00]]

    # Process object points if provided
    if objects is not None:
        radius = 4  # Radius for marking points
        for i, points in enumerate(objects):
            # Extract bounding box and bottom-right corner point
            bounding_box = [points[0], points[1], points[2], points[3]]
            point = [bounding_box[2], bounding_box[3]]

            # Mark the non-transformed image with red circles around the object points
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    if dx * dx + dy * dy <= radius * radius:
                        ny, nx = point[1] + dy, point[0] + dx
                        if 0 <= ny < height and 0 <= nx < width:
                            not_transformed_image[int(ny), int(nx)] = [255, 0, 0]

            # Transform the point using the homography matrix
            point_out = np.dot(H, [point[0], point[1], 1])
            x = int(point_out[0] / point_out[2])
            y = int(point_out[1] / point_out[2])

            # Mark the transformed image with red circles around the transformed points
            if 0 <= y < height and 0 <= x < width:
                for dy in range(-radius, radius + 1):
                    for dx in range(-radius, radius + 1):
                        if dx * dx + dy * dy <= radius * radius:
                            ny, nx = y + dy, x + dx
                            if 0 <= ny < height and 0 <= nx < width:
                                transformed_image[int(ny), int(nx)] = [255, 0, 0]

    # Process free space points if provided
    if free is not None:
        for i in range(len(free)):
            out = free[i]

            # Mark the non-transformed image with black points for free space
            if 0 <= out[1] < height and 0 <= out[0] < width:
                for dy in range(-radius, radius + 1):
                    for dx in range(-radius, radius + 1):
                        if dx * dx + dy * dy <= radius * radius:
                            ny, nx = out[1] + dy, out[0] + dx
                            if 0 <= ny < height and 0 <= nx < width:
                                not_transformed_image[int(ny / 1.6), int(nx / 1.6)] = [0, 0, 0]

            # Transform the free space points
            point_out = np.dot(H, [out[0] / 1.5, out[1] / 1.5, 1])
            x = int(point_out[0] / point_out[2])
            y = int(point_out[1] / point_out[2])

            # Mark the transformed image with black points for free space
            if 0 <= y < height and 0 <= x < width:
                for dy in range(-radius, radius + 1):
                    for dx in range(-radius, radius + 1):
                        if dx * dx + dy * dy <= radius * radius:
                            ny, nx = y + dy, x + dx
                            if 0 <= ny < height and 0 <= nx < width:
                                transformed_image[int(ny), int(nx)] = [0, 0, 0]

    # Process lane points if provided
    if lanes is not None:
        for index, cor in enumerate(lanes):
            x_lane, y_lane = cor[0], cor[1]
            for i in range(len(x_lane)):
                # Mark the non-transformed image with blue points for lanes
                if 0 <= y_lane[i] < height and 0 <= x_lane[i] < width:
                    for dy in range(-radius, radius + 1):
                        for dx in range(-radius, radius + 1):
                            if dx * dx + dy * dy <= radius * radius:
                                ny, nx = y_lane[i] + dy, x_lane[i] + dx
                                if 0 <= ny < height and 0 <= nx < width:
                                    not_transformed_image[int(ny / 1.6), int(nx / 1.6)] = [0, 0, 225]

                # Transform the lane points
                point_out = np.dot(H, [x_lane[i] / 1.5, y_lane[i] / 1.5, 1])
                x = int(point_out[0] / point_out[2])
                y = int(point_out[1] / point_out[2])

                # Mark the transformed image with blue points for lanes
                if 0 <= y < height and 0 <= x < width:
                    for dy in range(-radius, radius + 1):
                        for dx in range(-radius, radius + 1):
                            if dx * dx + dy * dy <= radius * radius:
                                ny, nx = y + dy, x + dx
                                if 0 <= ny < height and 0 <= nx < width:
                                    transformed_image[int(ny), int(nx)] = [0, 0, 225]

    # Return the transformed and non-transformed images
    return transformed_image, not_transformed_image




def map_points(points, canvas_width, canvas_height):
    mapped_points = []

    for closest_point in points:
        # print(closest_point)
        mapped_x = int(closest_point[0]*10) + canvas_width //2
        mapped_y = canvas_height - int(closest_point[1]*10)  # Flip y-axis to place origin at bottom
        mapped_points.append((mapped_x, mapped_y))
    return mapped_points
def map_points_lanes(points, canvas_width, canvas_height):
    lane_points = []
    for lane in points:
        mapped_points = []
        for closest_point in lane:
            # print(closest_point)
            mapped_x = int(closest_point[0]*20) + canvas_width //2
            mapped_y = canvas_height - int(closest_point[1]*20)  # Flip y-axis to place origin at bottom
            mapped_points.append((mapped_x, mapped_y))
        lane_points.append(mapped_points)
    return lane_points

def map_points_freespace(points, canvas_width, canvas_height):
    mapped_points = []

    for closest_point in points:
        # print(closest_point)
        mapped_x = int(closest_point[0]*20) + canvas_width //2
        mapped_y = canvas_height - int(closest_point[1]*20)  # Flip y-axis to place origin at bottom
        mapped_points.append((mapped_x, mapped_y))
    return mapped_points

class PointCloudProcessor:
    def __init__(self, transformation, obstacle_distance=10.0, visualize=True):
        """
        Initialize the PointCloudProcessor with transformation rules, obstacle distance threshold, and visualization option.

        Args:
            transformation (dict): Transformation rules for the coordinates.
            obstacle_distance (float): Distance threshold for identifying obstacles.
            visualize (bool): Whether to visualize the processed point clouds.
        """
        ecal_core.initialize(sys.argv, "Mapping Receiver")
        
        # Create a Protobuf Subscriber for the first topic
        self.subscriber1 = ProtoSubscriber("bounding_boxes", _data.Data)
        self.subscriber1.set_callback(self.callback_topic1)
        self.subscriber3 = ProtoSubscriber("lane_detection", _data.Data)
        self.subscriber3.set_callback(self.callback_topic3)
        # Create a Protobuf Subscriber for the second topic
        self.subscriber2 = ProtoSubscriber("depth", _data.Data)
        self.subscriber2.set_callback(self.callback_topic2)
        self.subscriber4 = ProtoSubscriber("free_space", _data.Data)
        self.subscriber4.set_callback(self.callback_topic4)
        self.image = None
        self.freespace_numpy = None
        self.object_numpy = None
        self.depth_numpy = None
        self.lanes_numpy = None
        self.transformation = transformation
        self.obstacle_distance = obstacle_distance
        self.visualize = visualize

    # Callback for receiving messages from the first topic
    def callback_topic1(self, topic_name, msg, time):
        object_bytes  = msg.data
        self.object_numpy  = pickle.loads(object_bytes)
        print("receiver for bounding boxes")

    # Callback for receiving messages from the second topic
    def callback_topic2(self, topic_name, msg, time):
        depth_bytes  = msg.data
        self.depth_numpy = pickle.loads(depth_bytes)

        print("receiver for depth")
    def callback_topic3(self, topic_name, msg, time):
        lane_bytes  = msg.data
        print(topic_name)
        self.lanes_numpy = pickle.loads(lane_bytes)
        # print("lanes :",topic_name," ",self.lanes_numpy)
        print("receiver for lanes")
    def callback_topic4(self, topic_name, msg, time):
        freespace_bytes  = msg.data
        print(topic_name)
        self.freespace_numpy = pickle.loads(freespace_bytes)
        # print("lanes :",topic_name," ",self.lanes_numpy)
        print("receiver for free_space")

    def create_bev(self,homo):

        #if not homo:

        point_clouds = []
        print(self.object_numpy,"data")
        if self.object_numpy is None or self.depth_numpy is None:
            #print("no data")
            return
        else :
            print("data available")

        if not homo:
         for i, points in enumerate(self.object_numpy):
            bounding_box = [points[0] * (640/1280), points[1]* (192/720), points[2]* (640/1280), points[3]* (192/720)]
            # print(bounding_box)
            output_file = str(i) + ".ply"
            # Generate the PLY file
            #print(bounding_box,"bounding_boxes")
            point_cloud = npy_to_ply.depth_to_ply_with_color_with_bbox(self.depth_numpy, self.image, bounding_box, output_file)
            point_clouds.append(point_cloud)
            #print("*2")

         free_space_points = npy_to_ply.process_points_to_point_cloud(self.freespace_numpy,self.depth_numpy)
         #print("*3")
         if self.lanes_numpy != None and self.object_numpy != None:
            #print(self.lanes_numpy,"self.numpy")
            lane_points = npy_to_ply.depth_map_to_point_cloud_lanes(self.lanes_numpy,self.depth_numpy)
            #print("*4")
            closest_points = self.process_point_clouds(point_clouds,lane_points=lane_points,free_space_points=free_space_points)
            #print("*5")
         elif self.object_numpy != None:
            closest_points = self.process_point_clouds(point_clouds,lane_points=lane_points,free_space_points=free_space_points)
            #print("*6")

        if homo:

         # Print debug information indicating the 'homo' block is executed
         print("homo")
         # Copying numpy arrays for objects, free space, lanes, and depth from class attributes
         objects = self.object_numpy.copy()
         free_space = self.freespace_numpy.copy()
         lanes = self.lanes_numpy.copy()
         depth = self.depth_numpy.copy()


         # Performing a homography transformation using the copied data
         # This likely transforms the view into a bird's-eye perspective

         image,not_image = homo_graphy(objects,free_space,lanes,depth)


         '''
         plt.figure(figsize=(8,8))
         plt.imshow(image,"gray")
         plt.show()
         plt.draw()  # Redraw the current figure
         plt.pause(0.01)  # Pause to allow the GUI to update
         print("test ***")
         ''' 
         #image = cv2.flip(image, 0)
         #not_mage = cv2.flip(not_image, 0)

         cv2.imshow("Bird's Eye View", image)
         #cv2.imshow("not bird's Eye View", not_image)

         key = cv2.waitKey(1)  # Wait 1 ms
         if key == ord('q'):  # Close window on pressing 'q'
            cv2.destroyAllWindows()
            return



    def process_point_clouds(self, point_clouds,free_space_points,lane_points = None):
        """
        Process multiple point clouds, find the closest point, and optionally visualize the results.

        Args:
            point_clouds (list): List of Open3D point cloud objects.

        Returns:
            list: Closest points and their distances.
        """
        all_points = []
        closest_points_info = []
        #print("#")

        if point_clouds :
         for pcd in point_clouds:

            #print("original points : ",pcd.points)
            # Convert points to a NumPy array and downsample
            points = np.asarray(pcd.points)
            #print("array points : ", points)

            points = self.downsample_points(points)
            #print("downsample points :  ",points)

            # Apply the transformation
            points = self.apply_transformation(points)
            #print("transformations : ", points)

            # Calculate distances from the origin
            distances = np.linalg.norm(points, axis=1)
            #print("distances : " ,distances)

            # Find the closest point
            min_dist_idx = np.argmin(distances)
            min_dist = distances[min_dist_idx]
            min_point = points[min_dist_idx]
            closest_points_info.append((min_dist, min_point))

            # Store all points for visualization if required
            all_points.append(points)
            # print("close point:", min_point)

        #print("#")

        lane_top_down = []
        for pcd in lane_points:
            points = np.asarray(pcd.points)
            # points = self.downsample_points(points)

            # Apply the transformation
            points = self.apply_transformation(points)
            lane_top_down.append(points)

        #print(lane_top_down,"lane points for visualizaation")

        free_space_points = np.asarray(free_space_points.points)
        free_space_points = self.apply_transformation(free_space_points)

        homo_depth(self,all_points)

        #print(free_space_points,"free space points")
        #print(closest_points_info,"closest point info")
        if self.visualize:
            if self.lanes_numpy != None:
                #print("self.labes numpy is not zero")
                #if all_points and closest_points_info :
                self.visualize_top_down_view(np.vstack(all_points), closest_points_info,lane_top_down,free_space_points)
                #else :
                #  self.visualize_top_down_view(None, None,lane_top_down,free_space_points)
            else:
                #if all_points and closest_points_info:
                self.visualize_top_down_view(np.vstack(all_points), closest_points_info,lane_top_down,free_space_points)
                #else :
                #self.visualize_top_down_view(None, None,lane_top_down,free_space_points)

        return closest_points_info

    def downsample_points(self, points, voxel_size=0.05):
        """
        Downsample points using voxel grid filtering.

        Args:
            points (ndarray): Input points to downsample.
            voxel_size (float): Size of the voxel grid.

        Returns:
            ndarray: Downsampled points.
        """
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        downsampled_pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
        return np.asarray(downsampled_pcd.points)

    def apply_transformation(self, points):
        """
        Apply coordinate transformations based on specified rules.

        Args:
            points (ndarray): Points to transform.

        Returns:
            ndarray: Transformed points.
        """
        homo=False
        H = [[-1.15327572e+00, -2.00632248e+00,  1.15588955e+03],
        [-3.84591236e-01, -3.13239799e+00,  1.36134408e+03],
        [-5.42854758e-04, -3.10839232e-03,  1.00000000e+00]]

        transformed_points = points.copy()

        transformed_points[:, 1] = points[:, 2]

        if homo:
         transformed_xy = transformed_points[:, :2].copy()
         #print(transformed_points[:, :2],"transformed_points")

         for index, row in enumerate(transformed_points[:, :2]):

             x,y = row[0],row[1]
             point_out = np.dot(H,[x,y,1])

             x_out = point_out[0] / point_out[2]
             y_out = point_out[1] / point_out[2]

             #print([x_out,y_out])
             transformed_xy[index] =  [x_out,y_out]


         return transformed_xy
        else:
          return transformed_points


    def visualize_top_down_view(self, points, closest_points_info,lane_points,free_space_points):
        """
        Visualize the top-down view with circles at the closest points.

        Args:
            points (ndarray): Combined array of all points.
            closest_points_info (list): List of closest points and distances.
        """
        ll_points = []
        canvas = np.ones((canvas_height, canvas_width, 3), dtype=np.uint8) * 255
        # for lane in lane_points:
        #     ll_points.append([lane[0],lane[0]])


        # Map and draw all points on the canvas
        # import pdb
        # pdb.set_trace()
        if closest_points_info is not None:
          dist, closest_points = zip(*closest_points_info)
        # print(points_2d)
        free_space_points_mapped = map_points_freespace(free_space_points, canvas_width, canvas_height)

        if closest_points_info is not None:
          mapped_points = map_points(closest_points, canvas_width, canvas_height)

        ll_mapped_points = map_points_lanes(lane_points, canvas_width, canvas_height)
        # ll_mapped_points =[(372, 738), (375, 737), (380, 740), (384, 740), (387, 739), (390, 738), (394, 738), (397, 738), (400, 740), (403, 742), (380, 740), (386, 739), (391, 738), (397, 738), (402, 741), (408, 740), (414, 738), (421, 736), (423, 744), (420, 760)]
        # print(mapped_points)
        # print(ll_mapped_points)
        # For mapped_points: Draw a center dot and an outer circle
        if closest_points_info is not None:
         for x, y in mapped_points:
            cv2.circle(canvas, (x, y), 3, (0, 0, 0), -1)  # Center dot (black)
            cv2.circle(canvas, (x, y), 10, (255, 0, 0), 2)  # Outer circle (blue)

        # For free_space_points_mapped: Draw a closed polygon
        if len(free_space_points_mapped) > 2:  # A polygon needs at least 3 points
            pts = np.array(free_space_points_mapped, np.int32)  # Convert points to NumPy array
            pts = pts.reshape((-1, 1, 2))  # Reshape for cv2.polylines
            cv2.polylines(canvas, [pts], isClosed=True, color=(0, 255, 0), thickness=2)  # Green polygon

        # For ll_mapped_points: Draw lines for each lane
        for lane in ll_mapped_points:
            if len(lane) > 1:  # A line requires at least 2 points
                for i in range(len(lane) - 1):
                    pt1 = tuple(lane[i])
                    pt2 = tuple(lane[i + 1])
                    cv2.line(canvas, pt1, pt2, color=(0, 255, 255), thickness=2)  # Yellow lane line


        # Draw the closest points and circles
        # for dist, closest_point in closest_points_info:
        #     mapped_closest_point = map_points([closest_point], canvas_width, canvas_height)[0]
        #     cv2.circle(canvas, mapped_closest_point, 5, (0, 0, 255), -1)  # Red point
        #     cv2.circle(canvas, mapped_closest_point, int(dist * canvas_width), (255, 0, 0), 1)  # Blue circle

        # Draw axis lines
        cv2.line(canvas, (0, canvas_height // 2), (canvas_width, canvas_height // 2), (0, 0, 0), 1)  # X-axis
        cv2.line(canvas, (canvas_width // 2, 0), (canvas_width // 2, canvas_height), (0, 0, 0), 1)  # Y-axis

        # Display the canvas
        cv2.imshow("Top-Down View of Point Clouds", canvas)
        cv2.waitKey(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process point clouds and find closest points.")
    parser.add_argument("--z_as_y", action="store_true", help="Project Z as Y.")
    parser.add_argument("--x_as_x", action="store_true", help="Keep X as X.")
    parser.add_argument("--y_as_x", action="store_true", help="Project Y as X.")
    parser.add_argument("--x_as_y", action="store_true", help="Project X as Y.")
    parser.add_argument("--negate_x", action="store_true", help="Negate X axis.")
    parser.add_argument("--negate_y", action="store_true", help="Negate Y axis.")
    parser.add_argument("--negate_z", action="store_true", help="Negate Z axis.")
    parser.add_argument("--obstacle_distance", type=float, default=10.0, help="Distance threshold for obstacles.")
    parser.add_argument("--visualize", action="store_true", help="Enable visualization.")

    args = parser.parse_args()

    transformation = {
        "z_as_y": args.z_as_y if args.x_as_x else True,
        "x_as_x": args.x_as_x,  # Default X as X if not specified
        "y_as_x": args.y_as_x,
        "x_as_y": args.x_as_y,
        "negate_x": args.negate_x,
        "negate_y": args.negate_y,
        "negate_z": args.negate_z,
    }

    args.visualize = True  # Enable visualization for this example
    homo = False
    # Example usage
    processor = PointCloudProcessor(transformation, args.obstacle_distance, args.visualize)
    while True:
    
        processor.create_bev(homo)

    # Mocked list of point clouds
    # Replace with loading real point clouds using Open3D, e.g., o3d.io.read_point_cloud
    
    # Validate the directory path
    # if not os.path.isdir(args.ply_dir):
    #     print("Provided path is not a directory.")
    #     sys.exit(1)

    # Get all PLY files in the directory
    
    # depth_map = np.load("../output/depth.npy")
    # image = cv2.imread("../output/test.png")
    # bb = np.load("../output/bb_boxes.npy")
    # # Convert BGR to RGB
    # image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    # i = 0
    # while True:
    #     point_clouds = []
    #     t1 = time.time()
    #     for points in bb:
    #         # Resize image and adjust depth map if necessary
    #         image = cv2.resize(image, (640, 192))
            
    #     # Bounding box coordinates [x_min, y_min, x_max, y_max]
    #         bounding_box = [points[0] * (640/1280), points[1]* (192/720), points[2]* (640/1280), points[3]* (192/720)]
    #         # print(bounding_box)
    #         output_file = str(i) + ".ply"
    #     # Generate the PLY file
    #         point_cloud = npy_to_ply.depth_to_ply_with_color_with_bbox(depth_map, image, bounding_box, output_file)
    #         point_clouds.append(point_cloud)
    #         i += 1

    #     closest_points = processor.process_point_clouds(point_clouds)
    #     print("fps", 1/ (time.time()-t1))
    # print("Closest points:", closest_points)
