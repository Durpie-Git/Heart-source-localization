import numpy as np
from scipy.signal import ShortTimeFFT

def compute_covariance_matrix(
                fs : int, 
                signal: np.ndarray, 
                nperseg: int, 
                target_freq: float = 500, 
                ) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute narrowband covariance matrix for a specific frequency bin.
    
    Parameters
    ----------
    fs : int
        Sampling frequency in Hz.
    signal : np.ndarray
        Multi-channel signal array of (n_channels, n_samples).
    nperseg : int
        Length of each segment for STFT.
    target_freq : float, optional
        Target frequency in Hz to extract (default: 500 Hz).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Frequency bins and covariance matrix at target frequency.
    """
    win = ('gaussian', 1e-2 * fs) # Gaussian window with 0.01 s standard deviation
    SFT = ShortTimeFFT.from_window(
        win, fs, nperseg, noverlap=0,
        scale_to='magnitude', phase_shift=None
    )
    Sx_all = SFT.stft(signal)
    f_bins = SFT.f

    # Find the bin index closest to the target frequency
    bin_idx = np.argmin(np.abs(f_bins - target_freq))
    
    print(f"Selected frequency bin: {f_bins[bin_idx]} Hz")

    X = Sx_all[:, bin_idx, :]
    Rx = np.cov(X)

    return (Rx, f_bins, f_bins[bin_idx])

from scipy.signal import butter, filtfilt

def butter_bandpass_zerophase(signal : np.ndarray, fs : int, f_low=10, f_high=800, order=2):
    """
    Zerophase bandpass Butterworth filter.
    
    Parameters
    ----------
    signal: np.ndarray 
        input signal
    fs: int
        sampling frequency [Hz]
    f_low: float
        lower cutoff frequency [Hz]
    f_high: float
        upper cutoff frequency [Hz]
    order: int
        filter order

    Returns
    -------
    filtered_signal: np.ndarray
        filtered signal
    """
    # Nyquist frequency
    nyq = fs / 2 

    ## Normalized cutoff frequencies
    low = f_low / nyq 
    high = f_high / nyq
    
    ## Apply Butterworth bandpass filter
    b, a = butter(order, [low, high], btype="band") # type: ignore
    filtered_signal = filtfilt(b, a, signal)   # forward-backward voor zero-phase

    return filtered_signal

