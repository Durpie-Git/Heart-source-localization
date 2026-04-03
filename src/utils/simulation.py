
import numpy as np

from ..algorithms.beamforming import compute_steering_matrix
from ..models.microphone import Microphone
from ..models.source import Source

def generate_simulated_signal(mics: list[Microphone], sources: list[Source], v: float, f0: float, snr: float):
    """
    Generates a simulated covariance matrix Rx for multiple uncorrelated sources.
    """
    M = len(mics)
    K = len(sources)
    
    # Mic positions (3, M)
    mic_pos = np.array([[m.x, m.y, m.z] for m in mics]).T
    
    # Source positions (3, K)
    source_pos = np.array([[s.x, s.y, s.z] for s in sources]).T
    
    A = compute_steering_matrix(mic_pos, source_pos, f0, v)  # Shape (M, K)

    sigma_n = 10**(-snr/20)
    R = A @ A.conj().T 
    Rn = np.eye(M, M) * (sigma_n**2)
    Rx = R + Rn

    return Rx
