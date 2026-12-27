import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. Parameter Setup (From Your Constraints)
# ==========================================
# Physical Dimensions
L_mm = 5.0           # Total physical width and height of the grid box (mm)
plate_V = 5.0        # Voltage on top plate (+5V), bottom plate is -5V

# Simulation Grid & Iterations
N = 120              # Grid size (resulting in N-1 = 119 cells per side)
iterations = 1000    # Number of relaxation steps

# Helper values for physical plotting
ds = L_mm / (N - 1)  # Physical grid spacing (mm per grid node)
x = np.linspace(-2.5, 2.5, N) # Physical x-axis coordinates (mm)
y = np.linspace(-2.5, 2.5, N) # Physical y-axis coordinates (mm)
X, Y = np.meshgrid(x, y)      # Meshgrid for plotting 

# Define Plate Placement (Index Calculation)
# Domain is [0, N-1] indices representing physical range [2.5, -2.5] (inverted Y axis)
# Row 0 = +2.5mm, Row N-1 = -2.5mm
top_plate_row_index = int(round((2.5 - (5.0/3.0)) / 5.0 * (N - 1)))    # 20
bottom_plate_row_index = int(round((2.5 - (-5.0/3.0)) / 5.0 * (N - 1))) # 100

# ==========================================
# 2. Initialize Grid & Define Solver Logic
# ==========================================
V = np.zeros((N, N)) # Potential grid, initialized to 0V everywhere

def enforce_boundaries(voltage_grid):
    """Resets plates to fixed values & enforces box boundaries."""
    # Capacitor Plates: Span the full grid width
    voltage_grid[top_plate_row_index, :] = plate_V
    voltage_grid[bottom_plate_row_index, :] = -plate_V
    
    # Outer Box Boundaries: Set top/bottom edges grounded (0V)
    # This creates the fringing effect outside the plate gap.
    voltage_grid[0, :] = 0     # Top boundary
    voltage_grid[-1, :] = 0    # Bottom boundary
    return voltage_grid

# Set initial plates and grounded walls
V = enforce_boundaries(V)

# ==========================================
# 3. Iterative Relaxation Solver
# ==========================================
for i in range(iterations):
    # Vectorized averaging of four neighbors (Up, Down, Left, Right)
    # for all interior points (skipping row/col 0 and row/col N-1)
    V[1:-1, 1:-1] = 0.25 * (V[:-2, 1:-1] + V[2:, 1:-1] + 
                             V[1:-1, :-2] + V[1:-1, 2:])
    
    # Re-enforce plate and boundary voltages
    V = enforce_boundaries(V)

# ==========================================
# 4. Post-Processing: Compute Electric Field E = -∇V
# ==========================================
# Compute components of gradient. gradient() returns (d/dy, d/dx).
# Dividing by physical spacing 'ds' puts field in physical units (V/mm)
Ey_gradient, Ex_gradient = np.gradient(-V, ds)

# ==========================================
# 5. Visualization: Two Separate Plots
# ==========================================

# Use tight_layout to make plot scaling physical and labels legible
params = {'axes.labelsize': 'large', 'xtick.labelsize': 'medium', 'ytick.labelsize': 'medium'}
plt.rcParams.update(params)

# ------------------------------------------
# FIGURE 1: Electric Potential V(x,y)
# ------------------------------------------
# (This plot remains unchanged)
plt.figure(1, figsize=(8, 6))
plt.title(f'Electric Potential V(x,y)\nFinite Parallel Plate Capacitor (Box Geometry) - {iterations} Iterations')

cmap_V = 'RdBu_r' # Red for +5V, Blue for -5V, White for 0V
potential_plot = plt.contourf(X, Y, V, levels=100, cmap=cmap_V)
plt.colorbar(potential_plot, label='Potential (Volts)', ticks=[-5, -2.5, 0, 2.5, 5])

plt.plot([-2.5, 2.5], [5.0/3.0, 5.0/3.0], color='black', linewidth=3)
plt.plot([-2.5, 2.5], [-5.0/3.0, -5.0/3.0], color='black', linewidth=3)
plt.text(-2.4, (5.0/3.0) + 0.1, '+5V', color='black', fontsize='small')
plt.text(-2.4, (-5.0/3.0) - 0.2, '-5V', color='black', fontsize='small')

plt.ylabel('y (mm)')
plt.xlabel('x (mm)')
plt.axis('equal') 
plt.xlim(-2.5, 2.5)
plt.ylim(-2.5, 2.5)

# ------------------------------------------
# FIGURE 2: Electric Field Vectors E(x,y)
# (COLOR SCHEME CHANGED)
# ------------------------------------------
plt.figure(2, figsize=(8, 6))
plt.title(f'Electric Field Vectors E(x,y)\nFinite Parallel Plate Capacitor (Box Geometry) - {iterations} Iterations')

# Calculate field magnitude |E| = sqrt(Ex^2 + Ey^2) for coloring
E_mag = np.sqrt(Ex_gradient**2 + Ey_gradient**2)

# Subsample data so arrows aren't crowded (every 6th point)
skip = 6 

# New Color Scheme Logic:
# 1. Background is clean white (removed plt.contourf background plot).
# 2. Use a distinct colormap for the vectors themselves. 'plasma' is excellent for sequential data.
cmap_E = plt.cm.plasma

# We need subsampled versions of the components and the magnitude for the quiver color parameter.
Ex_sub = Ex_gradient[::skip, ::skip]
Ey_sub = Ey_gradient[::skip, ::skip]
E_mag_sub = E_mag[::skip, ::skip]

# 3. Apply color to arrows using the magnitude (E_mag_sub).
# We maintain the small size (scale=4.0) requested previously.
quiv = plt.quiver(X[::skip, ::skip], Y[::skip, ::skip], 
                   Ex_sub, Ey_sub, 
                   E_mag_sub, # The color data parameter
                   cmap=cmap_E, # Applying the 'plasma' map
                   units='xy', scale=4.0, headwidth=4, pivot='middle', alpha=1.0)

# Add a colorbar linked specifically to the quiver plot
plt.colorbar(quiv, label='Field Magnitude |E| (V/mm)')

# Draw physical representation of the plates
# Changed back to dark color for visibility against the new colored vector field
plt.plot([-2.5, 2.5], [5.0/3.0, 5.0/3.0], color='gray', linewidth=3, alpha=0.5) 
plt.plot([-2.5, 2.5], [-5.0/3.0, -5.0/3.0], color='gray', linewidth=3, alpha=0.5)

plt.ylabel('y (mm)')
plt.xlabel('x (mm)')
plt.axis('equal')
plt.xlim(-2.5, 2.5)
plt.ylim(-2.5, 2.5)

# Standard matplotlib commands to show the final plots
plt.show()