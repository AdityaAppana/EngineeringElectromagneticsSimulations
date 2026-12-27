import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. Parameter Setup (From Your Constraints)
# ==========================================
L_mm = 5.0           
plate_V = 5.0        
N = 120              
iterations = 1000    
ds = L_mm / (N - 1)  

x = np.linspace(-2.5, 2.5, N) 
y = np.linspace(-2.5, 2.5, N) 
X, Y = np.meshgrid(x, y)      

# Row 0 = +2.5mm, Row N-1 = -2.5mm
top_plate_row_index = int(round((2.5 - (5.0/3.0)) / 5.0 * (N - 1)))    
bottom_plate_row_index = int(round((2.5 - (-5.0/3.0)) / 5.0 * (N - 1))) 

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

plt.plot([-2.5, 2.5], [5.0/3.0, 5.0/3.0], color='black', linewidth=3)
plt.plot([-2.5, 2.5], [-5.0/3.0, -5.0/3.0], color='black', linewidth=3)

plt.ylabel('y (mm)')
plt.xlabel('x (mm)')
plt.axis('equal') 
plt.xlim(-2.5, 2.5)
plt.ylim(-2.5, 2.5)

# ------------------------------------------
# FIGURE 2: Electric Field Vectors E(x,y)
# ------------------------------------------
plt.figure(2, figsize=(8, 6))
plt.title(f'Electric Field Vectors E(x,y)\n{iterations} Iterations')

skip = 6 
cmap_E = plt.cm.plasma

quiv = plt.quiver(X[::skip, ::skip], Y[::skip, ::skip], 
                   Ex_gradient[::skip, ::skip], Ey_gradient[::skip, ::skip], 
                   E_mag[::skip, ::skip], 
                   cmap=cmap_E, units='xy', scale=4.0, headwidth=4, pivot='middle', alpha=1.0)

plt.colorbar(quiv, label='Field Magnitude |E| (V/mm)')

plt.plot([-2.5, 2.5], [5.0/3.0, 5.0/3.0], color='gray', linewidth=3, alpha=0.5) 
plt.plot([-2.5, 2.5], [-5.0/3.0, -5.0/3.0], color='gray', linewidth=3, alpha=0.5)

plt.ylabel('y (mm)')
plt.xlabel('x (mm)')
plt.axis('equal')
plt.xlim(-2.5, 2.5)
plt.ylim(-2.5, 2.5)

# ------------------------------------------
# FIGURE 3: Field Magnitude Midline Profile
# (NEW CODE HERE)
# ------------------------------------------
plt.figure(3, figsize=(8, 5))
plt.title('Electric Field Magnitude |E| along Vertical Midplane (x = 0)')

# Find the middle column index
mid_col = N // 2 

# Get the physical y coordinates (Row 0 is 2.5mm, Row N-1 is -2.5mm)
y_physical = np.linspace(2.5, -2.5, N)

# Extract the field magnitude down the middle column
E_mag_midline = E_mag[:, mid_col]

plt.plot(y_physical, E_mag_midline, color='purple', linewidth=2)

# Add dashed lines to show exactly where the plates are
plt.axvline(x=5.0/3.0, color='gray', linestyle='--', label='Top Plate (+5V)')
plt.axvline(x=-5.0/3.0, color='gray', linestyle='--', label='Bottom Plate (-5V)')

plt.xlabel('y position (mm)')
plt.ylabel('Electric Field Magnitude |E| (V/mm)')
plt.grid(True, alpha=0.5)
plt.legend()

# Show all three plots
plt.show()