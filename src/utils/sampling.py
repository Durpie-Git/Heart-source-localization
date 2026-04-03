
import numpy as np
from numpy import ndarray

def generate_xyz_points(x_range : ndarray, y_range: ndarray, z_range: ndarray) -> ndarray:
    """
    Example: x_range = np.linspace(-1, 1, 100), y_range = np.linspace(-1, 1, 100)
    Generates a (3, N) array directly.

    Parameters
    ----------
    x_range: ndarray
        1D array of x coordinates
    y_range: ndarray
        1D array of y coordinates
    z_range: ndarray
        1D array of z coordinates
        
    Returns
    -------
    coords : ndarray
        (3, N) array of coordinates
    """
    X, Y, Z = np.meshgrid(x_range, y_range, z_range, indexing='ij')
    
    # Flatten the grids and stack them
    # X.ravel() creates a 1D view
    coords = np.vstack([
        X.ravel(), 
        Y.ravel(), 
        Z.ravel()
    ])
    
    return coords # grid (3, N)

def generate_spherical_points(center_pos: np.ndarray, radius: float, num_points: int):
    """
    Generates a 'cloud' of points within a sphere around a peak.
    center_pos: (3,) array [x, y, z] from your peak detection
    """
    # 1. Generate random or uniform distributions for r, theta, phi
    r = radius * np.random.uniform(0, 1, num_points)**(1/3) # Cube root ensures uniform volume density
    theta = np.random.uniform(0, 2 * np.pi, num_points)
    phi = np.arccos(np.random.uniform(-1, 1, num_points))

    # 2. Convert to Cartesian
    x = r * np.sin(phi) * np.cos(theta)
    y = r * np.sin(phi) * np.sin(theta)
    z = r * np.cos(phi)

    # 3. Shift to the peak location and stack into (3, N) matrix
    sphere_grid = np.vstack([x, y, z]) + center_pos[:, np.newaxis]
    
    return sphere_grid