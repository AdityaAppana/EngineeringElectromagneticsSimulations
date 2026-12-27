import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. Parameter Setup 
# ==========================================
L_mm = 5.0           
plate_V = 5.0        
N = 120              
iterations = 5000    # Increased iterations slightly as varying kappa takes longer to converge
ds = L_mm / (N - 1)  

x = np.linspace(-2.5, 2.5, N) 
y = np.linspace(-2.5, 2.5, N) 
X, Y = np.meshgrid(x, y)      

# Robustly find row indices for the plates based on actual Y coordinates
y_col = Y[:, 0]
top_plate_row_index = np.argmin(np.abs(y_col - (5.0/3.0)))
bottom_plate_row_index = np.argmin(np.abs(y_col - (-5.0/3.0)))

# ==========================================
# 2. Initialize Grid, Dielectrics, & Boundaries
# ==========================================
V = np.zeros((N, N)) 

# --- NEW: Define Dielectric Interface ---
kappa = np.ones((N, N))
kappa[Y > 0] = 4.0  # Top half (y > 0): k1 = 4
kappa[Y <= 0] = 1.0 # Bottom half (y < 0): k2 = 1

def enforce_boundaries(voltage_grid):
    voltage_grid[top_plate_row_index, :] = plate_V
    voltage_grid[bottom_plate_row_index, :] = -plate_V
    voltage_grid[0, :] = 0     # Bottom grounded wall
    voltage_grid[-1, :] = 0    # Top grounded wall
    return voltage_grid

V = enforce_boundaries(V)

# ==========================================
# 3. Iterative Relaxation Solver (Varying Kappa)
# ==========================================
# Calculate the effective dielectric constant between adjacent nodes
k_prev_y = 0.5 * (kappa[1:-1, 1:-1] + kappa[:-2, 1:-1])
k_next_y = 0.5 * (kappa[1:-1, 1:-1] + kappa[2:, 1:-1])
k_prev_x = 0.5 * (kappa[1:-1, 1:-1] + kappa[1:-1, :-2])
k_next_x = 0.5 * (kappa[1:-1, 1:-1] + kappa[1:-1, 2:])

k_sum = k_prev_y + k_next_y + k_prev_x + k_next_x

for i in range(iterations):
    # Weighted average using local dielectric constants
    V[1:-1, 1:-1] = (k_prev_y * V[:-2, 1:-1] + 
                     k_next_y * V[2:, 1:-1] + 
                     k_prev_x * V[1:-1, :-2] + 
                     k_next_x * V[1:-1, 2:]) / k_sum
    V = enforce_boundaries(V)

# ==========================================
# 4. Post-Processing: Compute Electric Field E = -∇V
# ==========================================
Ey_gradient, Ex_gradient = np.gradient(-V, ds)
E_mag = np.sqrt(Ex_gradient**2 + Ey_gradient**2)

# ==========================================
# 5. Visualization: Three Separate Plots
# ==========================================
params = {'axes.labelsize': 'large', 'xtick.labelsize': 'medium', 'ytick.labelsize': 'medium'}
plt.rcParams.update(params)

# ------------------------------------------
# FIGURE 1: Electric Potential V(x,y)
# ------------------------------------------
plt.figure(1, figsize=(8, 6))
plt.title(f'Electric Potential V(x,y) & Equipotentials\n{iterations} Iterations')

cmap_V = 'RdBu_r' 
potential_plot = plt.contourf(X, Y, V, levels=100, cmap=cmap_V)
plt.colorbar(potential_plot, label='Potential (Volts)', ticks=[-5, -2.5, 0, 2.5, 5])

line_levels = np.linspace(-5, 5, 21)
equipotential_lines = plt.contour(X, Y, V, levels=line_levels, colors='black', linewidths=0.6, alpha=0.6)
plt.clabel(equipotential_lines, inline=True, fontsize=8, fmt='%1.1f V')

plt.plot([-2.5, 2.5], [5.0/3.0, 5.0/3.0], color='black', linewidth=4)
plt.plot([-2.5, 2.5], [-5.0/3.0, -5.0/3.0], color='black', linewidth=4)
plt.axhline(0, color='green', linestyle=':', linewidth=2, label='Dielectric Interface (y=0)')
plt.legend(loc='upper right')

plt.ylabel('y (mm)')
plt.xlabel('x (mm)')
plt.axis('equal') 
plt.xlim(-2.5, 2.5)
plt.ylim(-2.5, 2.5)

# ------------------------------------------
# FIGURE 2: Electric Field Vectors E(x,y)
# ------------------------------------------
plt.figure(2, figsize=(8, 6))
plt.title(f'Electric Field E(x,y): Magnitude and Direction\n{iterations} Iterations')

cmap_E_bg = 'Blues'  
magnitude_plot = plt.contourf(X, Y, E_mag, levels=100, cmap=cmap_E_bg)
plt.colorbar(magnitude_plot, label='Field Magnitude |E| (V/mm)')

skip = 6 
offset = 3 

X_sub = X[offset::skip, offset::skip]
Y_sub = Y[offset::skip, offset::skip]
Ex_sub = Ex_gradient[offset::skip, offset::skip]
Ey_sub = Ey_gradient[offset::skip, offset::skip]

plt.quiver(X_sub, Y_sub, Ex_sub, Ey_sub, 
           color='black', units='xy', scale=5.0, headwidth=4, pivot='middle', alpha=0.8)

plt.plot([-2.5, 2.5], [5.0/3.0, 5.0/3.0], color='red', linewidth=4, label='Capacitor Plates')
plt.plot([-2.5, 2.5], [-5.0/3.0, -5.0/3.0], color='red', linewidth=4)
plt.axhline(0, color='green', linestyle=':', linewidth=2, label='Dielectric Interface (\u03ba1=4, \u03ba2=1)')
plt.legend(loc='upper right')

plt.ylabel('y (mm)')
plt.xlabel('x (mm)')
plt.axis('equal')
plt.xlim(-2.5, 2.5)
plt.ylim(-2.5, 2.5)
plt.tick_params(left=False, bottom=False)

# ------------------------------------------
# FIGURE 3: Field Magnitude Midline Profile
# ------------------------------------------
plt.figure(3, figsize=(8, 5))
plt.title('Electric Field Magnitude |E| along Vertical Midplane (x = 0)')

mid_col = N // 2 
y_physical = Y[:, mid_col]
E_mag_midline = E_mag[:, mid_col]

plt.plot(y_physical, E_mag_midline, color='purple', linewidth=2)

plt.axvline(x=5.0/3.0, color='gray', linestyle='--', label='Top Plate (+5V)')
plt.axvline(x=-5.0/3.0, color='gray', linestyle='--', label='Bottom Plate (-5V)')
plt.axvline(x=0, color='green', linestyle=':', linewidth=2, label='Dielectric Interface')

plt.xlabel('y position (mm)')
plt.ylabel('Electric Field Magnitude |E| (V/mm)')
plt.grid(True, alpha=0.5)
plt.legend()

plt.show()