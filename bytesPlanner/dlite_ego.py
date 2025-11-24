import math
import matplotlib.pyplot as plt
import random
import numpy as np
import time

show_animation = False
pause_time = 0.001
p_create_random_obstacle = 20


class Node:
    def __init__(self, x: int = 0, y: int = 0, cost: float = 0.0):
        self.x = x
        self.y = y
        self.cost = cost


def add_coordinates(node1: Node, node2: Node):
    new_node = Node()
    new_node.x = node1.x + node2.x
    new_node.y = node1.y + node2.y
    new_node.cost = node1.cost + node2.cost
    return new_node


def compare_coordinates(node1: Node, node2: Node):
    return node1.x == node2.x and node1.y == node2.y


class DStarLite:

    motions = [
        Node(1, 0, 1),
        Node(0, 1, 1),
        Node(-1, 0, 1),
        Node(0, -1, 1),
        Node(1, 1, math.sqrt(2)),
        Node(1, -1, math.sqrt(2)),
        Node(-1, 1, math.sqrt(2)),
        Node(-1, -1, math.sqrt(2))
    ]

    def __init__(self, ox: list, oy: list):
        self.x_min_world = int(min(ox))
        self.y_min_world = int(min(oy))
        self.x_max = int(abs(max(ox) - self.x_min_world))
        self.y_max = int(abs(max(oy) - self.y_min_world))
        self.obstacles = [Node(x - self.x_min_world, y - self.y_min_world)
                          for x, y in zip(ox, oy)]
        self.obstacles_xy = dict(((obstacle.x, obstacle.y), True) for obstacle in self.obstacles)

        self.start = Node(0, 0)
        self.goal = Node(0, 0)
        self.U = list()
        self.km = 0.0
        self.kold = 0.0
        self.rhs = self.create_grid(float("inf"))
        self.g = self.create_grid(float("inf"))
        self.detected_obstacles_xy = np.empty((0, 2))
        self.xy = np.empty((0, 2))
        if show_animation:
            self.detected_obstacles_for_plotting_x = list()
            self.detected_obstacles_for_plotting_y = list()
        self.initialized = False

    def create_grid(self, val: float):
        return np.full((self.x_max, self.y_max), val)

    def is_obstacle(self, node: Node):
        is_in_obstacles = (node.x, node.y) in self.obstacles_xy

        is_in_detected_obstacles = False
        if self.detected_obstacles_xy.shape[0] > 0:
            is_x_equal = self.detected_obstacles_xy[:, 0] == node.x
            is_y_equal = self.detected_obstacles_xy[:, 1] == node.y
            is_in_detected_obstacles = (is_x_equal & is_y_equal).any()

        return is_in_obstacles or is_in_detected_obstacles

    def c(self, node1: Node, node2: Node):
        if self.is_obstacle(node2):
            return math.inf
        new_node = Node(node1.x - node2.x, node1.y - node2.y)
        detected_motion = list(filter(lambda motion:
                                      compare_coordinates(motion, new_node),
                                      self.motions))
        return detected_motion[0].cost

    def h(self, s: Node):
        return 1

    def calculate_key(self, s: Node):
        return (min(self.g[s.x][s.y], self.rhs[s.x][s.y]) + self.h(s) + self.km, min(self.g[s.x][s.y], self.rhs[s.x][s.y]))

    def is_valid(self, node: Node):
        return 0 <= node.x < self.x_max and 0 <= node.y < self.y_max

    def get_neighbours(self, u: Node):
        return [add_coordinates(u, motion) for motion in self.motions if self.is_valid(add_coordinates(u, motion))]

    def pred(self, u: Node):
        return self.get_neighbours(u)

    def succ(self, u: Node):
        return self.get_neighbours(u)

    def initialize(self, start: Node, goal: Node):
        self.start.x = start.x - self.x_min_world
        self.start.y = start.y - self.y_min_world
        self.goal.x = goal.x - self.x_min_world
        self.goal.y = goal.y - self.y_min_world
        if not self.initialized:
            self.initialized = True
            self.U = list()
            self.km = 0.0
            self.rhs = self.create_grid(math.inf)
            self.g = self.create_grid(math.inf)
            self.rhs[self.goal.x][self.goal.y] = 0
            self.U.append((self.goal, self.calculate_key(self.goal)))
            self.detected_obstacles_xy = np.empty((0, 2))

    def update_vertex(self, u: Node):
        if not compare_coordinates(u, self.goal):
            self.rhs[u.x][u.y] = min([self.c(u, sprime) +
                                      self.g[sprime.x][sprime.y]
                                      for sprime in self.succ(u)])
        if any([compare_coordinates(u, node) for node, key in self.U]):
            self.U = [(node, key) for node, key in self.U
                      if not compare_coordinates(node, u)]
            self.U.sort(key=lambda x: x[1])
        if self.g[u.x][u.y] != self.rhs[u.x][u.y]:
            self.U.append((u, self.calculate_key(u)))
            self.U.sort(key=lambda x: x[1])

    def compare_keys(self, key_pair1: tuple[float, float],
                     key_pair2: tuple[float, float]):
        return key_pair1[0] < key_pair2[0] or \
               (key_pair1[0] == key_pair2[0] and key_pair1[1] < key_pair2[1])

    def compute_shortest_path(self):
        self.U.sort(key=lambda x: x[1])
        has_elements = len(self.U) > 0
        start_key_not_updated = self.compare_keys(
            self.U[0][1], self.calculate_key(self.start)
        )
        rhs_not_equal_to_g = self.rhs[self.start.x][self.start.y] != \
            self.g[self.start.x][self.start.y]
        while has_elements and start_key_not_updated or rhs_not_equal_to_g:
            self.kold = self.U[0][1]
            u = self.U[0][0]
            self.U.pop(0)
            if self.compare_keys(self.kold, self.calculate_key(u)):
                self.U.append((u, self.calculate_key(u)))
                self.U.sort(key=lambda x: x[1])
            elif (self.g[u.x, u.y] > self.rhs[u.x, u.y]).any():
                self.g[u.x, u.y] = self.rhs[u.x, u.y]
                for s in self.pred(u):
                    self.update_vertex(s)
            else:
                self.g[u.x, u.y] = math.inf
                for s in self.pred(u) + [u]:
                    self.update_vertex(s)
            self.U.sort(key=lambda x: x[1])
            start_key_not_updated = self.compare_keys(
                self.U[0][1], self.calculate_key(self.start)
            )
            rhs_not_equal_to_g = self.rhs[self.start.x][self.start.y] != \
                self.g[self.start.x][self.start.y]

    def detect_changes(self):
        changed_vertices = list()
        if len(self.spoofed_obstacles) > 0:
            for spoofed_obstacle in self.spoofed_obstacles[0]:
                if compare_coordinates(spoofed_obstacle, self.start) or \
                   compare_coordinates(spoofed_obstacle, self.goal):
                    continue
                changed_vertices.append(spoofed_obstacle)
                self.detected_obstacles_xy = np.concatenate(
                    (
                        self.detected_obstacles_xy,
                        [[spoofed_obstacle.x, spoofed_obstacle.y]]
                    )
                )
                if show_animation:
                    self.detected_obstacles_for_plotting_x.append(
                        spoofed_obstacle.x + self.x_min_world)
                    self.detected_obstacles_for_plotting_y.append(
                        spoofed_obstacle.y + self.x_min_world)
                    plt.plot(self.detected_obstacles_for_plotting_x,
                             self.detected_obstacles_for_plotting_y, ".k")
                    plt.pause(pause_time)
            self.spoofed_obstacles.pop(0)

        random.seed()
        if random.random() > 1 - p_create_random_obstacle:
            x = random.randint(0, self.x_max - 1)
            y = random.randint(0, self.y_max - 1)
            new_obs = Node(x, y)
            if compare_coordinates(new_obs, self.start) or \
               compare_coordinates(new_obs, self.goal):
                return changed_vertices
            changed_vertices.append(Node(x, y))
            self.detected_obstacles_xy = np.concatenate(
                (self.detected_obstacles_xy, [[new_obs.x, new_obs.y]]))
            if show_animation:
                self.detected_obstacles_for_plotting_x.append(
                    new_obs.x + self.x_min_world)
                self.detected_obstacles_for_plotting_y.append(
                    new_obs.y + self.x_min_world)
                plt.plot(self.detected_obstacles_for_plotting_x,
                         self.detected_obstacles_for_plotting_y, ".k")
                plt.pause(pause_time)
        return changed_vertices
    def plan(self, start: Node, goal: Node):
        """
        Plan the path using D* Lite.
        """
        self.initialize(start, goal)
        self.compute_shortest_path()

        # The resulting path will be stored here
        path = []

        # Backtrack from the start node to generate the path
        current_node = self.start
        while not compare_coordinates(current_node, self.goal):
            path.append([current_node.x + self.x_min_world, current_node.y + self.y_min_world])
            min_cost = math.inf
            next_node = None

            for neighbor in self.succ(current_node):
                if self.g[neighbor.x][neighbor.y] < min_cost:
                    min_cost = self.g[neighbor.x][neighbor.y]
                    next_node = neighbor

            if next_node is None:
                print("No path found")
                break

            current_node = next_node

        path.append([self.goal.x + self.x_min_world, self.goal.y + self.x_min_world])

        return path

    def update_obstacles(self):
        """
        This function updates the grid with obstacles detected by the robot's sensors.
        It assumes that `self.detected_obstacles_xy` is updated with new obstacle coordinates.
        """
        if len(self.detected_obstacles_xy) > 0:
            for obstacle in self.detected_obstacles_xy:
                x, y = obstacle
                self.obstacles_xy[(x, y)] = True
                self.update_vertex(Node(x, y))

            # Recompute the shortest path after obstacle update
            self.compute_shortest_path()

    def show_result(self, path):
        """
        Plot the result path on a grid.
        """
        if show_animation:
            plt.figure()
            plt.title("D* Lite Path Planning")
            plt.plot([self.start.x + self.x_min_world], [self.start.y + self.x_min_world], "go")
            plt.plot([self.goal.x + self.x_min_world], [self.goal.y + self.x_min_world], "ro")
            plt.plot([point[0] for point in path], [point[1] for point in path], "-b")
            plt.show()


def main():
    # Define the environment (map) size and obstacles
    ox, oy = [], []
    for i in range(100):
        ox.append(i)
        oy.append(i)

    # Initialize D* Lite grid planner
    dstar = DStarLite(ox, oy)

    # Define start and goal positions
    start = Node(10, 10)
    goal = Node(90, 90)

    # Plan the path
    path = dstar.plan(start, goal)

    # Show the result
    dstar.show_result(path)

    # Detect and update obstacles
    dstar.detect_changes()

    # Update the path after obstacles are detected
    updated_path = dstar.plan(start, goal)
    dstar.show_result(updated_path)


if __name__ == "__main__":
    main()
