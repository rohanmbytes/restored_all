import numpy as np
import matplotlib.pyplot as plt

# Simulation parameters
num_vehicles = 10
v_desired = 60  # Desired speed of the bike (m/s)
k = 0.1         # Responsiveness scaling factor
alpha = 1.5     # Weight for lateral velocity
bike_position = (0, 0)  # Bike's position in the simulation (center)

# Randomly generate vehicle data
np.random.seed(42)  # For reproducibility
distances = np.random.uniform(5, 50, num_vehicles)  # Distances to vehicles (m)
sizes = np.random.uniform(1, 3, num_vehicles)       # Vehicle sizes (scaling factor)
v_rel_z = np.random.uniform(-10, 10, num_vehicles)  # Longitudinal velocities (m/s)
v_rel_y = np.random.uniform(-5, 5, num_vehicles)    # Lateral velocities (m/s)
angles = np.random.uniform(0, 2 * np.pi, num_vehicles)  # Random directions

# Calculate influence and target velocity
influences = []
for i in range(num_vehicles):
    influence = ((v_rel_z[i] + alpha * abs(v_rel_y[i])) / distances[i]) * sizes[i]
    influences.append(influence)

I_total = sum(influences)
v_target = v_desired - k * I_total

# Print calculated target velocity
print(f"Target velocity: {v_target:.2f} m/s")

# Visualize the simulation environment
import matplotlib.animation as animation

# Simulation parameters
simulation_time = 100  # Total simulation time (seconds)
time_step = 0.1       # Time step for simulation (seconds)
num_steps = int(simulation_time / time_step)

# Initialize vehicle positions
vehicle_positions = [
    (bike_position[0] + distances[i] * np.cos(angles[i]), 
     bike_position[1] + distances[i] * np.sin(angles[i])) 
    for i in range(num_vehicles)
]

# Update vehicle positions based on velocities
def update_positions(vehicle_positions, v_rel_z, v_rel_y, time_step):
    new_positions = []
    for i, (x, y) in enumerate(vehicle_positions):
        dx = v_rel_z[i] * time_step  # Longitudinal velocity (x-axis)
        dy = v_rel_y[i] * time_step  # Lateral velocity (y-axis)
        new_positions.append((x + dx, y + dy))
    return new_positions

# Animation function
# Adjust target velocity based on vehicle positions (ahead or behind)
density_radius = 30  # Radius around the bike to calculate vehicle density (meters)
k_density = 2  # Scaling factor for density effect

# Compute target velocity including density adjustment
def compute_target_velocity_with_density(
    vehicle_positions, bike_position, v_rel_z, v_rel_y, sizes, alpha, k, k_density, v_desired, density_radius
):
    distances = [
        np.sqrt((x - bike_position[0])**2 + (y - bike_position[1])**2)
        for x, y in vehicle_positions
    ]
    influences = []
    velocity_adjustment = 0

    for i, (x, y) in enumerate(vehicle_positions):
        # Calculate relative position
        relative_x = x - bike_position[0]
        relative_y = y - bike_position[1]

        # Influence factor as before
        influence = ((v_rel_z[i] + alpha * abs(v_rel_y[i])) / distances[i]) * sizes[i]
        influences.append(influence)

        # Adjust target velocity based on relative longitudinal positions
        if relative_x > 0 and v_rel_z[i] < v_desired:  # Vehicle ahead and slower
            velocity_adjustment -= k * abs(v_desired - v_rel_z[i])
        elif relative_x < 0 and v_rel_z[i] > v_desired:  # Vehicle behind and faster
            velocity_adjustment += k * abs(v_rel_z[i] - v_desired)

    # Calculate density around the bike
    density = sum(1 for d in distances if d <= density_radius)
    density_adjustment = k_density * density

    I_total = sum(influences)
    v_target = v_desired - k * I_total + velocity_adjustment - density_adjustment  # Adjust for density
    return v_target, distances, density

# Animation function including density adjustment
def animate_with_density_adjustment(frame):
    global vehicle_positions

    # Update vehicle positions
    vehicle_positions = update_positions(vehicle_positions, v_rel_z, v_rel_y, time_step)
    
    # Recompute target velocity and distances
    v_target, distances, density = compute_target_velocity_with_density(
        vehicle_positions, bike_position, v_rel_z, v_rel_y, sizes, alpha, k, k_density, v_desired, density_radius
    )
    
    # Clear the plot
    ax.clear()
    
    # Plot bike and display target velocity
    ax.scatter(*bike_position, color='blue', s=100, label=f"Bike (v_target: {v_target:.2f} m/s, Density: {density})")
    
    # Plot vehicles
    for i, (x, y) in enumerate(vehicle_positions):
        color = 'red' if v_rel_z[i] < 0 else 'green'  # Red for slower, green for faster vehicles
        ax.scatter(x, y, color=color, s=sizes[i] * 50, alpha=0.7)
        ax.text(x, y, f"Vx: {v_rel_z[i]:.1f}, Vy: {v_rel_y[i]:.1f}\nD: {distances[i]:.1f} m", fontsize=8, ha='center')
    
    # Highlight the density radius
    circle = plt.Circle(bike_position, density_radius, color='blue', fill=False, linestyle='--', alpha=0.5)
    ax.add_artist(circle)
    
    # Set plot limits and labels
    ax.set_xlim(-100, 100)
    ax.set_ylim(-100, 100)
    ax.set_title("Bird's Eye View of Simulation Environment")
    ax.set_xlabel("X (meters)")
    ax.set_ylabel("Y (meters)")
    ax.legend()
    ax.grid(True)





# Setup the figure and axes
# fig, ax = plt.subplots(figsize=(8, 8))

# # Create animation
# ani = animation.FuncAnimation(fig, animate_with_density_adjustment, frames=num_steps, interval=time_step * 1000, repeat=False)

# # Show the animation
# plt.show()
