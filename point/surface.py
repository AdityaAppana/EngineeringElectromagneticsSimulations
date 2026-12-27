import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. Simulation Parameters
# ==========================================
R = 2.0                 # Radius of the grounded sphere
Q = 10e-5               # Point charge magnitude (100 microCoulombs)
a = 3.0                 # Position of point charge on x-axis (x = 4, y = 0)
k = 8.98755e9           # Coulomb's constant (N m^2 / C^2)

# Calculate Image Charge properties
Q_prime = -Q * (R / a)
a_prime = (R**2) / a

print(f"Real Charge: Q = {Q*1e6} uC at x = {a}")
print(f"Image Charge: Q' = {Q_prime*1e6} uC at x = {a_prime}")

# ==========================================
# 2. Induced Surface Charge Density Plot
# ==========================================
theta = np.linspace(0, 2*np.pi, 200)
# Analytical formula for induced surface charge density
sigma = -(Q * (a**2 - R**2)) / (4 * np.pi * R * (R**2 + a**2 - 2 * a * R * np.cos(theta))**1.5)

plt.figure(figsize=(8, 5))
# Convert theta to degrees for easier reading
plt.plot(np.degrees(theta), sigma * 1e6, color='purple', linewidth=2) 
plt.title('Induced Surface Charge Density on the Sphere')
plt.xlabel('Angle $\\theta$ (degrees)')
plt.ylabel('Surface Charge Density $\\sigma$ ($\\mu C / m^2$)')
plt.grid(True)
plt.xlim(0, 360)
plt.tight_layout()
plt.show()

# ==========================================
# 3. Setup Simulation Grid for V and E
# ==========================================
# Define the square region -6 <= x <= 6 and -6 <= y <= 6
x = np.linspace(-6, 6, 400)
y = np.linspace(-6, 6, 400)
X, Y = np.meshgrid(x, y)

# Distances from any point (x,y) to Q and Q'
r_Q = np.sqrt((X - a)**2 + Y**2)
r_Q_prime = np.sqrt((X - a_prime)**2 + Y**2)

# Prevent division by zero directly at the charge locations
r_Q = np.where(r_Q < 0.05, np.nan, r_Q)
r_Q_prime = np.where(r_Q_prime < 0.05, np.nan, r_Q_prime)

# Calculate Electric Potential V(x,y)
V = k * (Q / r_Q + Q_prime / r_Q_prime)

# Mask the interior of the sphere (Set V=0 inside the grounded sphere)
inside_sphere = (X**2 + Y**2) <= R**2
V[inside_sphere] = 0

# Calculate Electric Field E = -grad(V) analytically
# E = k * q * r_hat / r^2 = k * q * r_vec / r^3
Ex = k * Q * (X - a) / r_Q**3 + k * Q_prime * (X - a_prime) / r_Q_prime**3
Ey = k * Q * Y / r_Q**3 + k * Q_prime * Y / r_Q_prime**3

# Electric field inside a conducting sphere is zero
Ex[inside_sphere] = np.nan
Ey[inside_sphere] = np.nan

# ==========================================
# 4. Equipotential Contours Plot
# ==========================================
plt.figure(figsize=(8, 8))
# Create logarithmic-spaced contour levels for better visualization near the charge
levels = np.linspace(np.nanmin(V), np.nanmax(V)/5, 40)
contour = plt.contour(X, Y, V, levels=40, cmap='inferno')

# Draw the conducting sphere
sphere_circle = plt.Circle((0, 0), R, color='gray', zorder=2, label='Grounded Sphere')
plt.gca().add_patch(sphere_circle)

# Mark the charge locations
plt.plot(a, 0, 'ro', markersize=8, label=f'+Q ({Q*1e6} $\\mu C$)')
plt.plot(a_prime, 0, 'bo', markersize=6, label=f"Q' (Image)")

plt.title('Equipotential Contours')
plt.xlabel('x')
plt.ylabel('y')
plt.xlim(-6, 6)
plt.ylim(-6, 6)
plt.gca().set_aspect('equal')
plt.legend(loc='upper right')
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# ==========================================
# 5. Electric Field Vector Distribution Plot
# ==========================================
plt.figure(figsize=(8, 8))

# Using streamplot for a cleaner visualization of field lines
# We calculate the magnitude of E to color-code the field lines
E_mag = np.sqrt(Ex**2 + Ey**2)

plt.streamplot(X, Y, Ex, Ey, color=np.log(E_mag), cmap='viridis', density=1.5, arrowstyle='->')

# Draw the conducting sphere
sphere_circle = plt.Circle((0, 0), R, color='gray', zorder=3)
plt.gca().add_patch(sphere_circle)

# Mark the real charge
plt.plot(a, 0, 'ro', markersize=8, zorder=4, label='+Q')

plt.title('Electric Field Vector Distribution')
plt.xlabel('x')
plt.ylabel('y')
plt.xlim(-6, 6)
plt.ylim(-6, 6)
plt.gca().set_aspect('equal')
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()