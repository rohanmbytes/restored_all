import numpy as np
import heapq
import math
import matplotlib.pyplot as plt
import time
import random
# from scipy.interpolate import CubicSpline

visual = True
# Constants
GRID_SIZE = 2.0  # Grid resolution
ROBOT_RADIUS = 2.0  # Robot radius for collision checking
MAX_VEL = 1.0  # Maximum linear velocity
MAX_ANG_VEL = np.pi / 4  # Maximum angular velocity
ACC = 1  # Linear acceleration
ANG_ACC = np.pi / 8  # Angular acceleration
DT = 0.5  # Time step

# Helper functions
def euclidean_distance(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

# A* Algorithm
class AStarPlanner:
    def __init__(self, grid):
        self.grid = grid
        self.grid_size = GRID_SIZE

    def heuristic(self, node, goal):
        return euclidean_distance(node, goal)

    def get_neighbors(self, node):
        neighbors = []
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)]
        for dx, dy in directions:
            neighbor = (int(node[0] + dx), int(node[1] + dy))  # Ensure integer indices
            if 0 <= neighbor[0] < self.grid.shape[0] and 0 <= neighbor[1] < self.grid.shape[1]:
                if self.grid[neighbor] == 0:  # Free space
                    neighbors.append(neighbor)
        return neighbors

    def plan(self, start, goal):
        start = tuple(map(int, start))  # Ensure integers
        goal = tuple(map(int, goal))
        open_set = []
        heapq.heappush(open_set, (0, start))
        came_from = {}
        g_score = {start: 0}
        f_score = {start: self.heuristic(start, goal)}

        while open_set:
            _, current = heapq.heappop(open_set)
            if current == goal:
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(start)
                return path[::-1]

            for neighbor in self.get_neighbors(current):
                tentative_g_score = g_score[current] + euclidean_distance(current, neighbor)
                if tentative_g_score < g_score.get(neighbor, float('inf')):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g_score
                    f_score[neighbor] = tentative_g_score + self.heuristic(neighbor, goal)
                    if neighbor not in [x[1] for x in open_set]:
                        heapq.heappush(open_set, (f_score[neighbor], neighbor))
        return None  # Path not found

# Dynamic Window Approach
class DynamicWindowApproach:
    def __init__(self, config):
        self.config = config

    def calculate_trajectory(self, state, v, omega):
        trajectory = [state[:3]]
        time = 0
        while time <= self.config["predict_time"]:
            state = self.motion(state, v, omega)
            trajectory.append(state[:3])
            time += DT
        return np.array(trajectory)

    def motion(self, state, v, omega):
        x, y, theta = state[:3]
        x += v * np.cos(theta) * DT
        y += v * np.sin(theta) * DT
        theta += omega * DT
        return np.array([x, y, theta, v, omega])

    def calculate_dynamic_window(self, state):
        Vs = [0, MAX_VEL, -MAX_ANG_VEL, MAX_ANG_VEL]
        return Vs

    def calculate_cost(self, trajectory, goal, obstacles):
        # Goal cost
        goal_cost = euclidean_distance(trajectory[-1][:2], goal[:2])

        # Obstacle cost
        min_distance = float('inf')
        for obs in obstacles:
            dist = np.min(np.linalg.norm(trajectory[:, :2] - obs, axis=1))
            if dist < ROBOT_RADIUS:
                return float('inf')  # Collision
            min_distance = min(min_distance, dist)
        obstacle_cost = 1.0 / min_distance

        return goal_cost + obstacle_cost

    def plan(self, state, goal, obstacles):
        best_trajectory = None
        min_cost = float('inf')
        Vs = self.calculate_dynamic_window(state)
        for v in np.arange(Vs[0], Vs[1], ACC * DT):
            for omega in np.arange(Vs[2], Vs[3], ANG_ACC * DT):
                trajectory = self.calculate_trajectory(state, v, omega)
                cost = self.calculate_cost(trajectory, goal, obstacles)
                if cost < min_cost:
                    min_cost = cost
                    best_trajectory = trajectory
        return best_trajectory

# Main Planner
class Planner:
    def __init__(self, grid, start, goal):
        self.grid = grid
        self.state = np.array([start[0], start[1], 0.0, 0.0, 0.0])  # x, y, theta, v, omega
        self.goal = np.array(goal)
        # self.astar = AStarPlanner(grid)
        self.dwa = DynamicWindowApproach({"predict_time": 11.0})
        self.previous_path = []
        # self.path = self.astar.plan(start, goal)

    def update_obstacles(self, new_obstacles):
        for obs in new_obstacles:
            self.grid[obs[0], obs[1]] = 1
        # self.astar = AStarPlanner(grid)
        # self.path = self.astar.plan(self.state[:2], self.goal)

    def update_goal(self, new_goal):
        self.goal = np.array(new_goal, dtype=int)  # Ensure integer conversion
        # self.path = self.astar.plan(self.state[:2], self.goal)

    def run(self, obstacles_callback, goal_callback):
        current_obstacles = []  # List to store current obstacle positions
        while euclidean_distance(self.state[:2], self.goal[:2]) > GRID_SIZE:
            start_time = time.time()
            
            # Update obstacles dynamically
            new_obstacles = obstacles_callback()
            # Remove some obstacles randomly
            if current_obstacles:
                current_obstacles = [
                    obs for obs in current_obstacles if random.random() > 0.5  # 50% chance to remove
                ]
            # Add new obstacles
            current_obstacles.extend(new_obstacles)
            self.update_obstacles(current_obstacles)
            try:
                print(self.path)
                # x_vals, y_vals = zip(*points)

                # # Fit a cubic spline (for illustration)
                # spline = CubicSpline(x_vals, y_vals, bc_type='natural')

                # # Generate points for plotting the spline
                # self.x_plot = np.linspace(min(x_vals), max(x_vals), 100)
                # self.y_plot = spline(self.x_plot)
                x_vals, y_vals = zip(*self.path)
                coefficients = np.polyfit(x_vals, y_vals, 2)
                quadratic_fit = np.poly1d(coefficients)
                self.x_plot = np.linspace(min(x_vals), max(x_vals), 100)
                self.y_plot = quadratic_fit(self.x_plot)
            except :
                pass
            # Update goal dynamically
            new_goal = goal_callback()
            if new_goal:
                self.update_goal(new_goal)
            
            # Plan and execute trajectory
            trajectory = self.dwa.plan(self.state, self.goal, current_obstacles)
            # trajectory = self.dwa.plan(self.state, self.goal, current_obstacles)
            if trajectory is not None:
                # self.previous_path.append(self.state[:2])  # Store current position
                self.state = trajectory[0]
                if visual:
                    self.visualize(current_obstacles, trajectory=trajectory)
            else:
                if visual:
                    self.visualize(current_obstacles)
            end_time = time.time()
            fps = 1.0 / (end_time - start_time)
            print(f"FPS: {fps:.2f}")


    def visualize(self, obstacles, trajectory=None):
        # Reuse the figure instance
        if not hasattr(self, 'fig'):  # Check if the figure is already created
            self.fig, self.ax = plt.subplots(figsize=(6, 6))
            self.ax.set_xlim(0, self.grid.shape[0])
            self.ax.set_ylim(0, self.grid.shape[1])
            self.ax.set_aspect('equal', adjustable='box')

        # Clear the axes for the next frame
        self.ax.clear()
        self.ax.set_xlim(0, self.grid.shape[0])
        self.ax.set_ylim(0, self.grid.shape[1])

        # Plot the previous path
        if self.previous_path:
            prev_path_array = np.array(self.previous_path)
            self.ax.plot(prev_path_array[:, 0], prev_path_array[:, 1], color='purple', linestyle='-', label='Previous Path')

        # Plot the planned future trajectory
        if trajectory is not None:
            self.ax.plot(trajectory[:, 0], trajectory[:, 1], color='orange', label='Future Trajectory')
            for point in trajectory:
                self.ax.add_patch(plt.Circle(point[:2], 0.1, color='orange', alpha=0.5))

        # Plot the goal as a red circle
        goal_circle = plt.Circle(self.goal[:2], ROBOT_RADIUS, color='red', fill=True, alpha=0.5)
        self.ax.add_patch(goal_circle)
        
        # Plot the robot as a green circle
        robot_circle = plt.Circle(self.state[:2], ROBOT_RADIUS, color='green', fill=True, alpha=0.5)
        self.ax.add_patch(robot_circle)
        
        # Plot obstacles as gray circles
        for obs in obstacles:
            obstacle_circle = plt.Circle(obs, ROBOT_RADIUS, color='gray', fill=True, alpha=0.5)
            self.ax.add_patch(obstacle_circle)

        # Add legend and pause for visualization
        plt.legend()
        plt.pause(0.1)  # Pause to update the visualization

# Example Usage
grid = np.zeros((20, 20))  # Define the grid

# Define start, goal, and obstacles
start = (10, 2)  # Bottom-center
goal = (10, 18)  # Top-center

# Place an obstacle in between
obstacle = (10, 10)  # Middle-center
grid[obstacle] = 1  # Mark the obstacle on the grid

# Initialize Planner
planner = Planner(grid, start, goal)

# Define dynamic obstacles callback
def dynamic_obstacles():
    # Additional random obstacles if needed (can be kept empty for this scenario)
    return [(10, 10)]

# Define moving goal callback
def moving_goal():
    # Keep the goal fixed for this setup
    return None

# Run the planner
planner.run(
    obstacles_callback=dynamic_obstacles,
    goal_callback=moving_goal
)

