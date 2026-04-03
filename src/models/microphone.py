import numpy as np
from dataclasses import dataclass
from typing import Optional

@dataclass
class Microphone:
    ## Position
    x : float
    y : float
    z : float

    channel_data : Optional[np.ndarray] ## (N,) signal data
    sample_rate : Optional[int]
    description : Optional[str]
    disabled : bool = False

def get_array_geometry(mics: list[Microphone]) -> np.ndarray:
    """Extracts (3, M) position matrix from a list of mics."""
    return np.array([[m.x, m.y, m.z] for m in mics]).T

def get_array_data(mics: list[Microphone]) -> np.ndarray:
    """Extracts (M, N) signal matrix."""
    return np.array([m.channel_data for m in mics])