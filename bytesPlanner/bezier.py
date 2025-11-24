import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

def bernstein_poly(i, n, t):
    """Compute Bernstein polynomial value."""
    return np.math.comb(n, i) * (t ** i) * ((1 - t) ** (n - i))

def bezier_curve(control_points, t_vals):
    """Compute points on the Bézier curve for given t values."""
    n = len(control_points) - 1
    curve = np.zeros((len(t_vals), 2))
    for i, t in enumerate(t_vals):
        for j, cp in enumerate(control_points):
            curve[i] += bernstein_poly(j, n, t) * cp
    return curve

def objective(control_points, t_vals, points):
    """Objective function for least squares minimization."""
    control_points = control_points.reshape(-1, 2)
    curve = bezier_curve(control_points, t_vals)
    return np.sum((curve - points) ** 2)

def fit_bezier(points, degree):
    """Fit a Bézier curve of the given degree to points."""
    t_vals = np.linspace(0, 1, len(points))  # Parameterize t values
    # Initial guess: evenly spaced points as control points
    initial_guess = np.linspace(points[0], points[-1], degree + 1).flatten()
    # Minimize the objective function
    result = minimize(objective, initial_guess, args=(t_vals, points), method='L-BFGS-B')
    return result.x.reshape(-1, 2)

# Example usage
points = np.array([[0, 0], [1, 2], [2, 3], [4, 0]])  # Given points
degree = 3  # Cubic Bézier curve
control_points = fit_bezier(points, degree)

# Plotting
t_vals = np.linspace(0, 1, 100)
fitted_curve = bezier_curve(control_points, t_vals)

plt.figure(figsize=(8, 6))
plt.plot(points[:, 0], points[:, 1], 'ro', label="Given Points")
plt.plot(fitted_curve[:, 0], fitted_curve[:, 1], 'b-', label="Fitted Bézier Curve")
plt.plot(control_points[:, 0], control_points[:, 1], 'go--', label="Control Points")
for i, cp in enumerate(control_points):
    plt.text(cp[0], cp[1], f'P{i}', fontsize=10, color='green')

plt.title("Bézier Curve Fitting")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.grid(True)
plt.show()
