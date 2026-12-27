import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. Parameter Setup 
# ==========================================
L_mm = 5.0           
plate_V = 5.0        
N = 120              
iterations = 10000    
ds = L_mm / (N - 1)  

x = np.linspace(-2.5, 2.5, N) 
y = np.linspace(-2.5, 2.5, N) 
X, Y = np.meshgrid(x, y)      

# Calculate index based on bottom-up array (y starts at -2.5 at row 0)
top_plate_row_index = int(round(((5.0/3.0) - (-2.5)) / 5.0 * (N - 1)))    
bottom_plate_row_index = int(round(((-5.0/3.0) - (-2.5)) / 5.0 * (N - 1)))

# ==========================================
# 2. Initialize Grid & Define Solver Logic
# ==========================================
V = np.zeros((N, N)) 

def enforce_boundaries(voltage_grid):
    voltage_grid[top_plate_row_index, :] = plate_V
    voltage_grid[bottom_plate_row_index, :] = -plate_V
    voltage_grid[0, :] = 0     
    voltage_grid[-1, :] = 0    
    return voltage_grid

V = enforce_boundaries(V)

# ==========================================
# 3. Iterative Relaxation Solver
# ==========================================
for i in range(iterations):
    V[1:-1, 1:-1] = 0.25 * (V[:-2, 1:-1] + V[2:, 1:-1] + 
                             V[1:-1, :-2] + V[1:-1, 2:])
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

plt.ylabel('y (mm)')
plt.xlabel('x (mm)')
plt.axis('equal') 
plt.xlim(-2.5, 2.5)
plt.ylim(-2.5, 2.5)

# ------------------------------------------
# FIGURE 2: Electric Field Vectors E(x,y) & Magnitude
# ------------------------------------------
plt.figure(2, figsize=(8, 6))
plt.title(f'Electric Field E(x,y): Magnitude and Direction\n{iterations} Iterations')

cmap_E_bg = 'Blues'  
magnitude_plot = plt.contourf(X, Y, E_mag, levels=100, cmap=cmap_E_bg)
plt.colorbar(magnitude_plot, label='Field Magnitude |E| (V/mm)')

# Overlay the vector arrows 
skip = 6 
offset = 3 # Start slightly inside the grid so arrows don't hang over the edges

# Slicing the arrays starting at 'offset' to prevent boundary overlap
X_sub = X[offset::skip, offset::skip]
Y_sub = Y[offset::skip, offset::skip]
Ex_sub = Ex_gradient[offset::skip, offset::skip]
Ey_sub = Ey_gradient[offset::skip, offset::skip]

plt.quiver(X_sub, Y_sub, Ex_sub, Ey_sub, 
           color='black', units='xy', scale=4.0, headwidth=4, pivot='middle', alpha=0.8)

plt.plot([-2.5, 2.5], [5.0/3.0, 5.0/3.0], color='red', linewidth=4, label='Capacitor Plates')
plt.plot([-2.5, 2.5], [-5.0/3.0, -5.0/3.0], color='red', linewidth=4)
plt.legend(loc='upper right')

plt.ylabel('y (mm)')
plt.xlabel('x (mm)')
plt.axis('equal')
plt.xlim(-2.5, 2.5)
plt.ylim(-2.5, 2.5)

# Remove the tiny axis tick marks for a cleaner look, but keep the labels
plt.tick_params(left=False, bottom=False)

# ------------------------------------------
# FIGURE 3: Field Magnitude Midline Profile
# ------------------------------------------
plt.figure(3, figsize=(8, 5))
plt.title('Electric Field Magnitude |E| along Vertical Midplane (x = 0)')

mid_col = N // 2 
y_physical = np.linspace(2.5, -2.5, N)
E_mag_midline = E_mag[:, mid_col]

plt.plot(y_physical, E_mag_midline, color='purple', linewidth=2)

plt.axvline(x=5.0/3.0, color='gray', linestyle='--', label='Top Plate (+5V)')
plt.axvline(x=-5.0/3.0, color='gray', linestyle='--', label='Bottom Plate (-5V)')

plt.xlabel('y position (mm)')
plt.ylabel('Electric Field Magnitude |E| (V/mm)')
plt.grid(True, alpha=0.5)
plt.legend()

# Show all three plots
plt.show()