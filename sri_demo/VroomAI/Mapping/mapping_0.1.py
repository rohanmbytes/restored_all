# ---------------------------------------------
# PointCloud → BEV / Homography Visualizer 
# ---------------------------------------------
#
# High level: The script subscribes to multiple eCAL topics (objects/lanes/depth/free-space/ids),
# converts depth + image crops to point clouds, projects them into a top‑down (BEV-ish) plane,
# optionally applies a homography, and draws a 2D canvas visualization.
# ---------------------------------------------

import homography                 # Your module for homography I/O and transforms
import open3d as o3d              # Open3D for point cloud ops (voxel downsampling, geometry containers)
import numpy as np                # NumPy for numerical operations
import argparse                   # For parsing command line flags
import matplotlib.pyplot as plt   # (Imported but not used in the shown code) plotting/visualization
import time                       # Timing and timestamps
import cv2                        # OpenCV for image drawing and file IO
from depthmap_tools import npy_to_ply  # Your helper module for depth→PLY / point cloud extraction
import ecal.core.core as ecal_core     # eCAL core init/shutdown
from ecal.core.publisher import ProtoPublisher  # eCAL Proto publisher (Protobuf)
import ecal.core.core as ecal_core              # (Duplicate import; harmless but redundant)
from ecal.core.subscriber import ProtoSubscriber # eCAL Proto subscriber (Protobuf)
import pathlib as Path            # Path utils (aliased as Path)
import pickle                     # For serializing/deserializing python objects
import os, sys                    # OS/system interfaces

# Extend sys.path so relative imports (like proto_messages) work when running this file directly
sys.path.append(str(Path.Path(__file__).absolute().parent)+"/")
print("getting the path-------------------")
print(str(Path.Path(__file__).absolute().parent)+"/")

# Compute BASE_DIR as the parent of this file's parent folder
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print("Base dir--- ", BASE_DIR)
# Add BASE_DIR so that top-level packages (proto_messages) can be found
sys.path.append(BASE_DIR)

print(sys.path)  # Debug: show sys.path after modifications

# Import generated protobuf Python module (adjust to your actual package layout)
import proto_messages.schemas.proto.data_pb2 as _data

# Canvas dimensions for the 2D top-down visualization (pixels)
canvas_width = 1280
canvas_height = 720

# Toggle to select data source: True → use depth→point-cloud BEV; False → use homography projections
DEPTH_MAP = True


# -----------------------------------------------------
# (COMMENTED OUT) Homography projection example function
# -----------------------------------------------------
'''
# Example function showing how object/lanes/freespace could be projected via a fixed homography.
# Kept as reference. Your main flow instead uses depth-derived 3D→2D mapping when DEPTH_MAP=True.

def homo_graphy(objects,lanes,free,ids):
    if objects is not None:
        radius = 4
        transformed_objects = []
        H = np.array([[-1.95754964e-01, -1.02899387e+00,  6.15035797e+02],
                      [-6.79996544e-02, -1.53795725e+00,  8.29494904e+02],
                      [-9.49715844e-05, -1.92721558e-03,  1.00000000e+00]])

        for i, points in enumerate(objects):
            bounding_box = [points[0], points[1], points[2], points[3]]
            middle_bottom_x = (bounding_box[0] + bounding_box[2]) / 2
            middle_bottom_y = bounding_box[3]
            transformed_point = np.dot(H, [middle_bottom_x.cpu(), middle_bottom_y.cpu(), 1])
            transformed_x = transformed_point[0] / transformed_point[2]
            transformed_y = transformed_point[1] / transformed_point[2]

            bbox_cx = (bounding_box[0] + bounding_box[2]) / 2
            bbox_cy = (bounding_box[1] + bounding_box[3]) / 2

            min_distance = float('inf')
            matched_id = None

            for objectID, centroid in ids.items():
                cx, cy = centroid
                distance = np.sqrt((bbox_cx.cpu() - cx) ** 2 + (bbox_cy.cpu() - cy) ** 2)
                if distance < min_distance:
                    min_distance = distance
                    matched_id = objectID

            transformed_objects.append([matched_id, min_distance, (transformed_x, transformed_y)])

    if lanes is not None:
        transformed_lanes = []
        for index, cor in enumerate(lanes):
            x_lane, y_lane = cor[0], cor[1]
            mapped_lanes = []
            for i in range(len(x_lane)):
                point_out = np.dot(H, [x_lane[i], y_lane[i], 1])
                x = int(point_out[0] / point_out[2])
                y = int(point_out[1] / point_out[2])
                mapped_lanes.append((x, y))
            transformed_lanes.append(mapped_lanes)

    transformed_free = []
    return transformed_objects, transformed_lanes, transformed_free
'''

# -----------------------------
# Utilities for 3D→2D mapping
# -----------------------------

def map_points(points, canvas_width, canvas_height):
    """Map (x,y) points in meters-ish to canvas pixel coords.
    Origin is middle bottom; X rightwards, Y upwards.
    """
    mapped_points = []
    for closest_point in points:
        mapped_x = int(closest_point[0] * 10) + canvas_width // 2  # scale + shift center
        mapped_y = canvas_height - int(closest_point[1] * 10)      # invert Y so bottom is zero
        mapped_points.append((mapped_x, mapped_y))
    return mapped_points


def map_points_lanes(points, canvas_width, canvas_height):
    """Map list of polylines (lanes), each a list of (x,y) points, into canvas pixels."""
    lane_points = []
    for lane in points:
        mapped_points = []
        for closest_point in lane:
            mapped_x = int(closest_point[0] * 10) + canvas_width // 2
            mapped_y = canvas_height - int(closest_point[1] * 10)
            mapped_points.append((mapped_x, mapped_y))
        lane_points.append(mapped_points)
    return lane_points


def map_points_freespace(points, canvas_width, canvas_height):
    """Map free-space polygon points (x,y) into canvas pixel coords."""
    mapped_points = []
    for closest_point in points:
        mapped_x = int(closest_point[0] * 10) + canvas_width // 2
        mapped_y = canvas_height - int(closest_point[1] * 10)
        mapped_points.append((mapped_x, mapped_y))
    return mapped_points


# -------------------------------------------
# Core Processor: subscriptions + BEV/visual
# -------------------------------------------
class PointCloudProcessor:
    def __init__(self, transformation, obstacle_distance=10.0, visualize=True):
        """
        Initialize the point cloud processor.
        - Subscribes to eCAL topics
        - Stores incoming arrays
        - Publishes homography-projected points
        - Allows BEV visualization from depth-derived point clouds
        """
        
        ecal_core.initialize(sys.argv, "Mapping Receiver")  # Start eCAL for this process

        # Subscribe to object bounding boxes (expects pickled numpy array of boxes)
        self.subscriber1 = ProtoSubscriber("low_points", _data.Data)
        self.subscriber1.set_callback(self.callback_topic1)

        # Subscribe to lanes (expects pickled lane data structure)
        self.subscriber3 = ProtoSubscriber("lane_detection", _data.Data)
        self.subscriber3.set_callback(self.callback_topic3)

        # Subscribe to depth map (expects pickled numpy array)
        self.subscriber2 = ProtoSubscriber("depth", _data.Data)
        self.subscriber2.set_callback(self.callback_topic2)

        # Subscribe to free-space polygon/points
        self.subscriber4 = ProtoSubscriber("free_space", _data.Data)
        self.subscriber4.set_callback(self.callback_topic4)

        # Subscribe to tracker IDs with centroids mapping {id: (cx, cy)}
        self.subscriber5 = ProtoSubscriber("ids", _data.Data)
        self.subscriber5.set_callback(self.callback_topic5)

        # Publisher for homography-projected points \n# (list of points serialized as pickle into _data.Data)
        self.pub_hbb = ProtoPublisher("homo_points", _data.Data)

        # Runtime holders for last received messages / state
        self.image = None
        self.counter = 0              # for naming output frames
        self.prev_time = time.time()  # for velocity
        self.prev_points_info = None  # previous closest-points for velocity est.
        self.freespace_numpy = None
        self.object_numpy = np.array([])
        self.depth_numpy = None
        self.lanes_numpy = None
        self.ids_numpy = None

        # Config
        self.transformation = transformation
        self.obstacle_distance = obstacle_distance
        self.visualize = visualize

    # ------------ eCAL Callbacks ------------
    def callback_topic1(self, topic_name, msg, time_):
        """Objects callback: unpickle bounding boxes array."""
        object_bytes = msg.data
        self.object_numpy = pickle.loads(object_bytes)
        # print("receiver for bounding boxes")

    def callback_topic2(self, topic_name, msg, time_):
        """Depth callback: unpickle depth map (H×W float array)."""
        depth_bytes = msg.data
        self.depth_numpy = pickle.loads(depth_bytes)
        print("receiver for depth")

    def callback_topic3(self, topic_name, msg, time_):
        """Lanes callback: unpickle lane representation."""
        lane_bytes = msg.data
        print(topic_name)
        self.lanes_numpy = pickle.loads(lane_bytes)
        print("receiver for lanes")

    def callback_topic4(self, topic_name, msg, time_):
        """Free-space callback: unpickle free-space points/polygon."""
        freespace_bytes = msg.data
        print(topic_name)
        self.freespace_numpy = pickle.loads(freespace_bytes)
        print("receiver for free_space")

    def callback_topic5(self, topic_name, msg, time_):
        """IDs callback: unpickle mapping {track_id: (cx, cy)} in image coords."""
        ids_bytes = msg.data
        print(topic_name)
        self.ids_numpy = pickle.loads(ids_bytes)
        print("receiver for ids")

    # ---------------- Velocity ----------------
    def get_velocity(self, closest_points_info):
        """
        Compute per-axis velocities from consecutive frames.
        closest_points_info: list of tuples (id, (x, y))  — but NOTE: your code currently
        stores entries as (id, distance, (x, y)). See bug note below.

        Returns: (vel_x_list, vel_y_list, object_ids)
        """
        vel_x, vel_y, object_ids = [], [], []
        current_time = time.time()

        # Need previous frame data to compute velocities; otherwise early-out
        if self.prev_points_info is None or self.prev_time is None or current_time is None:
            return vel_x, vel_y, object_ids

        delta_time = current_time - self.prev_time
        if delta_time <= 0:
            raise ValueError("delta_time must be positive (current_time > prev_time).")

        # BUG NOTE: self.prev_points_info is treated like a dict below, but code assigns a list.
        # If you want O(1) lookup by id, store prev_points_info as a dict: {id: (x, y)}.
        for obj in closest_points_info:
            # Expect (obj_id, (x, y)) or (obj_id, dist, (x, y))
            if len(obj) == 2:
                obj_id, (x, y) = obj
            else:
                obj_id, _, (x, y) = obj

            if isinstance(self.prev_points_info, dict) and obj_id in self.prev_points_info:
                prev_x, prev_y = self.prev_points_info[obj_id]
                velocity_x = (x - prev_x) / delta_time
                velocity_y = (y - prev_y) / delta_time
                vel_x.append(velocity_x)
                vel_y.append(velocity_y)
                object_ids.append(obj_id)

        # Store for next frame; ideally as dict
        # self.prev_points_info = {obj_id: (x, y) for obj_id, _, (x,y) in closest_points_info}
        self.prev_points_info = closest_points_info
        return vel_x, vel_y, object_ids

    # -------------- BEV builder ---------------
    def create_bev(self):
        """Create BEV from depth map + image-space bboxes + lanes + free-space."""
        closest_points_info = free_space_points = lane_points = vel_x = vel_y = None

        if DEPTH_MAP:
            point_clouds_with_ids = []

            # Require both object boxes and depth; otherwise nothing to do
            if self.object_numpy is None or self.depth_numpy is None:
                return

            print(self.ids_numpy)
            print("innnnnn")

            # Build a point cloud per detected object by cropping depth within its bbox
            for i, points in enumerate(self.object_numpy):
                # Scale bbox from RGB (1280×720) into depth (640×192). Adjust factors if your sizes differ.
                bounding_box = [
                    points[0] * (640/1280),
                    points[1] * (192/720),
                    points[2] * (640/1280),
                    points[3] * (192/720)
                ]

                # Compute bbox center (image coords)
                bbox_cx = (bounding_box[0] + bounding_box[2]) / 2
                bbox_cy = (bounding_box[1] + bounding_box[3]) / 2

                # Match this bbox to a track ID by nearest centroid distance
                min_distance = float('inf')
                matched_id = None
                for (objectID, centroid) in self.ids_numpy.items():
                    cx, cy = centroid
                    # NOTE: .cpu() implies torch tensors; if these are floats, remove .cpu().
                    distance = np.sqrt((bbox_cx - cx) ** 2 + (bbox_cy - cy) ** 2)
                    if distance < min_distance:
                        min_distance = distance
                        matched_id = objectID

                # Create a PLY/point cloud from depth restricted to the bbox region
                output_file = str(i) + ".ply"
                point_cloud = npy_to_ply.depth_to_ply_with_color_with_bbox(
                    self.depth_numpy, self.image, bounding_box, output_file
                )
                point_clouds_with_ids.append((matched_id, point_cloud))

            # Free-space points from depth (optional)
            free_space_points = np.array([])
            try:
                free_space_points = npy_to_ply.process_points_to_point_cloud(
                    self.freespace_numpy, self.depth_numpy
                )
            except Exception:
                pass

            # Lane points from depth (optional)
            if self.lanes_numpy:
                lane_points = npy_to_ply.depth_map_to_point_cloud_lanes(
                    self.lanes_numpy, self.depth_numpy
                )
                closest_points, closest_points_info, free_space_points, lane_points = self.process_point_clouds(
                    point_clouds_with_ids, lane_points=lane_points, free_space_points=free_space_points
                )
            elif self.object_numpy is not None:
                closest_points, closest_points_info, free_space_points, lane_points = self.process_point_clouds(
                    point_clouds_with_ids, lane_points=lane_points, free_space_points=free_space_points
                )

            vel_x, vel_y, _ = self.get_velocity(closest_points_info)

        else:
            # Alternative flow: directly map objects/lanes/free-space via homography
            if self.lanes_numpy:
                transformed_objects, transformed_lanes, transformed_free = homo_graphy(
                    self.object_numpy, self.lanes_numpy, self.freespace_numpy, self.ids_numpy
                )
                vel_x, vel_y, _ = self.get_velocity(closest_points_info)
                closest_points_info, free_space_points, lane_points = (
                    transformed_objects, transformed_free, transformed_lanes
                )
                self.visualize_top_down_view(transformed_objects, transformed_lanes, transformed_free)

        return closest_points_info, free_space_points, lane_points, vel_x, vel_y

    # ------------ Homography publisher ------------
    def get_homo(self, H):
        """Apply homography H to each object's 'lowest_point' (?) and publish them as homo_points."""
        homo_points = []
        for lowest_point in self.object_numpy:
            # Assumes homography.apply_homography_to_point(point, H) returns (x', y')
            hpoint = homography.apply_homography_to_point(lowest_point, H)
            homo_points.append(hpoint)

        # Serialize and publish as protobuf message
        bb_bytes = pickle.dumps(np.array(homo_points.copy()))
        bb_proto = _data.Data()
        bb_proto.data = bb_bytes
        self.pub_hbb.send(bb_proto)

        if not homo_points:
            print("published empty list")
        else:
            print("homo graphy points", homo_points)

    # -------------- Point cloud ops --------------
    def process_point_clouds(self, point_clouds_with_ids, free_space_points, lane_points=None):
        """
        - Downsample and transform each object's point cloud
        - Pick its closest point to origin (for BEV markers)
        - Process lanes/free-space similarly
        - Optionally visualize
        Returns: (closest_points, closest_points_info, free_space_points_topdown, lane_top_down)
        """
        all_points = []
        closest_points_info = []
        closest_points = []

        for matched_id, pcd in point_clouds_with_ids:
            points = np.asarray(pcd.points)              # Nx3 array
            points = self.downsample_points(points)      # reduce density
            points = self.apply_transformation(points)   # map 3D axes into (x,y) plane
            if len(points) == 0:
                continue

            distances = np.linalg.norm(points, axis=1)   # distance from origin in XY plane
            min_dist_idx = np.argmin(distances)
            min_dist = distances[min_dist_idx]
            min_point = points[min_dist_idx]

            closest_points_info.append((matched_id, min_dist, min_point))
            closest_points.append((min_dist, min_point))
            all_points.append(points)

        # Lanes → transform each polyline
        lane_top_down = []
        try:
            for pcd in lane_points:
                points = np.asarray(pcd.points)
                points = self.apply_transformation(points)
                lane_top_down.append(points)
        except Exception:
            pass

        # Free-space → as point cloud to top-down
        free_space_points_td = np.array([[]])
        try:
            free_space_points_ = np.asarray(free_space_points.points)
            free_space_points_td = self.apply_transformation(free_space_points_)
        except Exception:
            pass

        # Visualization (forced true below)
        self.visualize = True
        print("viz flag:", self.visualize)
        self.visualize_top_down_view(closest_points_info, lane_top_down, free_space_points_td)

        return closest_points, closest_points_info, free_space_points_td, lane_top_down

    def downsample_points(self, points, voxel_size=0.05):
        """Voxel-grid downsample using Open3D; returns Nx3 array."""
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        downsampled_pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
        return np.asarray(downsampled_pcd.points)

    def apply_transformation(self, points):
        """
        Remap axes to define the top-down plane.
        Current mapping:
          X' = X (unchanged)
          Y' = Z (project depth to vertical axis in BEV)
          (Y is ignored)
        """
        transformed_points = points.copy()
        transformed_points[:, 1] = points[:, 2]  # put Z into Y'
        return transformed_points

    # -------------- 2D canvas renderer --------------
    def visualize_top_down_view(self, closest_points_info, lane_points, free_space_points):
        """Draw objects, lanes, free-space onto a 2D canvas and save PNG to ../output_map."""
        canvas = np.ones((canvas_height, canvas_width, 3), dtype=np.uint8) * 255

        # Extract just the (x,y) points from closest_points_info
        closest_points = []
        try:
            ids, dist, closest_points = zip(*closest_points_info)  # unpack if nonempty
        except Exception:
            pass

        # Map free-space polygon to canvas coords
        free_space_points_mapped = []
        if DEPTH_MAP:
            try:
                free_space_points_mapped = map_points_freespace(
                    free_space_points, canvas_width, canvas_height
                )
            except Exception:
                pass
            mapped_points = map_points(closest_points, canvas_width, canvas_height)
            ll_mapped_points = map_points_lanes(lane_points, canvas_width, canvas_height)
        else:
            mapped_points, ll_mapped_points, free_space_points_mapped = (
                closest_points, lane_points, free_space_points
            )

        # Draw object markers (center dot + ring)
        for x, y in mapped_points:
            cv2.circle(canvas, (int(x), int(y)), 3, (0, 0, 0), -1)   # small black dot
            cv2.circle(canvas, (int(x), int(y)), 10, (255, 0, 0), 2) # blue ring

        # Draw free-space polygon if available
        if len(free_space_points_mapped) > 2:
            pts = np.array(free_space_points_mapped, np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [pts], isClosed=True, color=(0, 255, 0), thickness=2)

        # Draw lane polylines
        for lane in ll_mapped_points:
            if len(lane) > 1:
                for i in range(len(lane) - 1):
                    pt1 = tuple(lane[i])
                    pt2 = tuple(lane[i + 1])
                    cv2.line(canvas, pt1, pt2, color=(0, 255, 255), thickness=2)

        # Draw axes (optional visual aid)
        cv2.line(canvas, (0, canvas_height // 2), (canvas_width, canvas_height // 2), (0, 0, 0), 1)
        cv2.line(canvas, (canvas_width // 2, 0), (canvas_width // 2, canvas_height), (0, 0, 0), 1)

        # Save output image (NOTE: ensure the folder exists!)
        output_dir = "../output_map"
        os.makedirs(output_dir, exist_ok=True)  # <— create if missing (added)
        filename = f"Path_Visualization_{self.counter}.png"
        cv2.imwrite(os.path.join(output_dir, filename), canvas)
        self.counter += 1


# -----------------------------
# Main entry point / CLI flags
# -----------------------------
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

    # Build a transformation config from flags (currently not fully applied in apply_transformation)
    transformation = {
        "z_as_y": args.z_as_y if args.x_as_x else True,  # NOTE: This condition seems unintended
        "x_as_x": args.x_as_x,
        "y_as_x": args.y_as_x,
        "x_as_y": args.x_as_y,
        "negate_x": args.negate_x,
        "negate_y": args.negate_y,
        "negate_z": args.negate_z,
    }

    args.visualize = False  # Force off via code; CLI flag is effectively ignored here

    # Modes
    bev = False            # If True, build BEV from depth
    homo = True            # If True, publish homography points

    # Load homography from YAML file using your helper
    H = homography.load_homography_from_yaml('homography.yaml')

    # Instantiate processor (starts eCAL receivers)
    processor = PointCloudProcessor(transformation, args.obstacle_distance, args.visualize)

    # Main processing loop (infinite)
    while True:
        prev_time = time.time()

        if bev:
            # Build BEV and (intended) publish multiple topics with results
            result = processor.create_bev()
            if result is None:
                pass
            else:
                obj_pts, freespace, lanes, vel_x, vel_y = result

                # Serialize for publishing below
                lanes_bytes = pickle.dumps(lanes)
                bb_bytes = pickle.dumps(obj_pts)
                free_space_bytes = pickle.dumps(freespace)
                vel_y_bytes = pickle.dumps(vel_x)
                vel_x_bytes = pickle.dumps(vel_y)

                # NOTE: The following publishers are referenced but not defined in this script.
                # You likely intended to create ProtoPublisher instances:
                #   pub_lanes_bev = ProtoPublisher("lanes_bev", _data.Data)
                #   pub_bb_bev    = ProtoPublisher("bb_bev", _data.Data)
                #   pub_freespace_bev = ProtoPublisher("freespace_bev", _data.Data)
                #   pub_vel_y     = ProtoPublisher("vel_y", _data.Data)
                #   pub_vel_x     = ProtoPublisher("vel_x", _data.Data)
                # Without these definitions, the following sends will raise NameError.

                # ll_proto = _data.Data(); ll_proto.data = lanes_bytes; pub_lanes_bev.send(ll_proto)
                # bb_proto = _data.Data(); bb_proto.data = bb_bytes;   pub_bb_bev.send(bb_proto)
                # freespace_proto = _data.Data(); freespace_proto.data = free_space_bytes; pub_freespace_bev.send(freespace_proto)
                # vel_y_proto = _data.Data(); vel_y_proto.data = vel_y_bytes; pub_vel_y.send(vel_y_proto)
                # vel_x_proto = _data.Data(); vel_x_proto.data = vel_x_bytes; pub_vel_x.send(vel_x_proto)

        if homo:
            # Publish homography points based on current object_numpy
            processor.get_homo(H)

