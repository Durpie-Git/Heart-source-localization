import numpy as np

from ..models.microphone import Microphone, get_array_geometry

def compute_steering_matrix(
        microphone_positions: np.ndarray, 
        xyz_points: np.ndarray, 
        frequency: float, 
        v: float
        ) -> np.ndarray:
    """Compute steering matrix for M microphones and N points.
    
    Parameters
    -----------
    microphone_positions : np.ndarray
        (3, M) array of microphone positions.
    xyz_points : np.ndarray
        (3, N) array of points where steering vectors are computed.
    frequency : float
        Frequency (e.g., 500) [Hz].
    v : float
        Speed of sound (e.g., 343) [m/s].

    Returns
    -------
    np.ndarray
        Steering matrix of shape (M, N).
    """
    # Broadcasting distance: (3, M, 1) - (3, 1, N) -> (3, M, N)
    diff = microphone_positions[:, :, np.newaxis] - xyz_points[:, np.newaxis, :]
    dist = np.linalg.norm(diff, axis=0) # Result: (M, N)
    dist = np.maximum(dist, 1e-12)
  
    omega = 2 * np.pi * frequency
    # Vectorized phase and amplitude calculation
    A = (1 / dist) * np.exp(-1j * (omega * dist / v))
    #A = np.exp(-1j * (omega * dist / v))

    A = A / np.linalg.norm(A, axis=0)
    return A 

def music(Rx : np.ndarray, 
          Q : int, 
          microphones : list[Microphone],
          xyz_points: np.ndarray, 
          v: float, 
          f0: float
          ) -> np.ndarray:
    """Compute the MUSIC spectrum over given points.
    
    Parameters
    ----------
    Rx : numpy.ndarray
        The covariance matrix of shape (M, M) where M is the number of microphones.
    Q : int
        The number of sources.
    microphones : list[Microphone]
        List of Microphone objects in the array.
    xyz_points : numpy.ndarray
        The points at which to evaluate the MUSIC spectrum, shape (3, N).
    v : float
        Speed of sound (e.g., 343) [m/s].
    f0 : float
        Frequency (e.g., 500) [Hz].
    Returns
    -------
    numpy.ndarray
        The MUSIC spectrum values at each point, shape (N,).
    """
    M = len(microphones)
    _, eigenvecs = np.linalg.eigh(Rx)
    Un = eigenvecs[:, :(M - Q)]
    Un_UnH = Un @ Un.conj().T 
    
    microphone_positions = get_array_geometry(microphones) # Shape (3, M)

    A = compute_steering_matrix(microphone_positions, xyz_points, f0, v) # Shape (M, N)
    
    # Compute a^H * (UnUnH) * a for all N points at once, instead of using a python loop
    denom = np.einsum('mi,mj,ji->i', A.conj(), Un_UnH, A) # Shape (N,)
    return 1.0 / np.abs(denom)

def mvdr(Rx : np.ndarray, 
         microphones : list[Microphone],
         xyz_points: np.ndarray, 
         v: float, 
         f0: float) -> np.ndarray:
    """
    Computes the MVDR power spectrum over a grid of points.
    
    Parameters
    ----------
    Rx : numpy.ndarray
        The received signal covariance matrix (M x M).
    microphones : list[Microphone]
        List of Microphone objects in the array.
    xyz_points : numpy.ndarray
        (3, N) array of 3D positions where power is evaluated.
    v : float
        Speed of sound (e.g., 343) [m/s].
    f0 : float
        Frequency (e.g., 500) [Hz].
    
    Returns
    -------
    numpy.ndarray
        MVDR power values for each position (N,).
    """
    Rx_inv = np.linalg.pinv(Rx)

    microphone_positions = get_array_geometry(microphones) # Shape (3, M)

    A = compute_steering_matrix(microphone_positions, xyz_points, f0, v)

    # Compute a^H * Rx_inv * a for all N points
    denom = np.einsum('mi,mj,ji->i', A.conj(), Rx_inv, A)
    return 1.0 / np.abs(denom)

__all__ = [
    "compute_steering_matrix",
    "music",
    "mvdr",
]
