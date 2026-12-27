import numpy as np
import matplotlib.pyplot as plt

# --- 1. Simulation Parameters & Grid Setup ---
N = 100          # 100 x 100 computational grid
V = np.zeros((N, N))

# Initialize with a linear gradient from 0 to 100 to speed up convergence
for i in range(N):
    V[i, :] = i * (100.0 / (N - 1))

# Define boundary conditions function so we can re-apply them easily
def apply_boundaries(V_grid):
    V_grid[0, :] = 0          # Bottom boundary (ground)
    V_grid[-1, :] = 100       # Top boundary (cloud)
    V_grid[:50, 50] = 0       # Needle conductor (x=50, y=0 to 49)
    
    # Neumann boundary conditions for the left and right edges 
    # (assumes the plates extend infinitely horizontally)
    V_grid[:, 0] = V_grid[:, 1]
    V_grid[:, -1] = V_grid[:, -2]
    return V_grid

V = apply_boundaries(V)

# --- 2. Solve Laplace's Equation (Iterative Method) ---
tolerance = 1e-4
max_iterations = 20000

for iteration in range(max_iterations):
    V_old = V.copy()
    
    # Vectorized Jacobi iteration for interior points
    V[1:-1, 1:-1] = 0.25 * (V_old[2:, 1:-1] + V_old[:-2, 1:-1] + 
                            V_old[1:-1, 2:] + V_old[1:-1, :-2])
    
    # Re-apply fixed boundary conditions after each update
    V = apply_boundaries(V)
    
    # Check for convergence
    max_diff = np.max(np.abs(V - V_old))
    if max_diff < tolerance:
        print(f"Simulation converged after {iteration} iterations.")
        break

# --- 3. Compute Electric Field ---
# E = -∇V. np.gradient returns the gradient in the y-direction first, then x.
Ey, Ex = np.gradient(-V)

# --- 4. Plot the Results ---
fig, ax = plt.subplots(figsize=(8, 8))

# Heat map of the potential distribution
# We use origin='lower' so the ground (index 0) is at the bottom of the image
heatmap = ax.imshow(V, cmap='inferno', origin='lower', extent=[0, N, 0, N])
plt.colorbar(heatmap, label='Electric Potential $V$')

# Overlay Electric Field Vectors
# Subsample the arrows so the plot isn't too cluttered (e.g., plot every 4th point)
skip = 4
x = np.arange(0, N)
y = np.arange(0, N)
X, Y = np.meshgrid(x, y)

# Plot quiver (vectors)
ax.quiver(X[::skip, ::skip], Y[::skip, ::skip], 
          Ex[::skip, ::skip], Ey[::skip, ::skip], 
          color='white', scale=50, alpha=0.8)

# Formatting
ax.set_title("Electrostatic Potential and Electric Field Vectors")
ax.set_xlabel("X Grid")
ax.set_ylabel("Y Grid (Height)")
plt.show()