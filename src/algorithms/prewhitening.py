import glob
import os
import numpy as np
import librosa

def train_nmf_bases(V, K, iterations=100):
    """
    Train nmf bases

    Parameters
    ----------
    V : np.ndarray
        Magnitude spectrogram of training data (F x L)
    K : int
        Number of basis vectors

    Returns
    -------
    W : np.ndarray
        Learned basis vectors (F x K)
    """
    F, L = V.shape
    W = np.random.rand(F, K) + 1e-10
    H = np.random.rand(K, L) + 1e-10
    
    ones = np.ones((F, L))
    
    for _ in range(iterations):
        H *= (W.T @ (V / (W @ H + 1e-10))) / (W.T @ ones + 1e-10)
        W *= ((V / (W @ H + 1e-10)) @ H.T) / (ones @ H.T + 1e-10)
        W /= np.sum(W, axis=0)
        
    return W

def estimate_activations(V, W_s, W_n, iterations=50):
    """
    Testing Phase: Estimates temporal activations H for fixed bases W.

    Parameters
    ----------
    V : numpy.ndarray
        PSD of noisy signal (F x L),
        with F frequency bins and L time frames.
    W_s : numpy.ndarray
        Pre-trained spectral basis matrix for speech source, shape (F x Ks).
    W_n : numpy.ndarray
        Pre-trained spectral basis matrix for noise source, shape (F x Kn).
    iterations : int, optional
        Iterations to perform.

    Returns
    -------
    H_s : numpy.ndarray
        Estimated temporal activations for speech, shape (Ks, L).
    H_n : numpy.ndarray
        Estimated temporal activations for noise, shape (Kn, L).
    """
    F, L = V.shape
    Ks, Kn = W_s.shape[1], W_n.shape[1]
    W = np.hstack([W_s, W_n]) ## (Eq 20)
    H = np.random.rand(Ks + Kn, L) + 1e-10
    ones = np.ones((F, L))
    
    for _ in range(iterations):
        # Update H only, W is fixed (Eq 19)
        H *= (W.T @ (V / (W @ H + 1e-10))) / (W.T @ ones + 1e-10)
        
    return H[:Ks, :], H[Ks:, :]

def prewhiten_signal(x, W_s, W_n, target_snr_db=0):
    """
    Apply prewhitening filter to input signal x.
    Handles both single-channel and multi-channel input.

    Parameters
    ----------
    x : np.ndarray
        Input signal (1D or 2D array)
    W_s : np.ndarray
        NMF basis vectors for signal
    W_n : np.ndarray
        NMF basis vectors for noise
    target_snr_db : float
        Target signal-to-noise ratio in decibels

    Returns
    -------
    np.ndarray
        Prewhitened signal (same shape as input)
    """
    # Handle multi-channel input by processing each channel
    if x.ndim > 1:
        prewhitened_channels = []
        for channel in x:
            prewhitened_channels.append(_prewhiten_single_channel(channel, W_s, W_n, target_snr_db))
        return np.vstack(prewhitened_channels)
    else:
        return _prewhiten_single_channel(x, W_s, W_n, target_snr_db)

def _prewhiten_single_channel(x, W_s, W_n, target_snr_db=0):
    """
    Apply prewhitening filter to a single channel.

    Parameters
    ----------
    x : np.ndarray
        Input signal (1D array)
    W_s : np.ndarray
        NMF basis vectors for signal
    W_n : np.ndarray
        NMF basis vectors for noise
    target_snr_db : float
        Target signal-to-noise ratio in decibels

    Returns
    -------
    np.ndarray
        Prewhitened signal (1D array)        
    """
    # STFT
    X = librosa.stft(x)
    V_x = np.abs(X)**2  # Spectral variance of noisy signal
    
    # Estimate signal and noise PSD using NMF 
    H_s, H_n = estimate_activations(np.sqrt(V_x), W_s, W_n)
    v_s_est = (W_s @ H_s)**2
    v_n_est = (W_n @ H_n)**2
    
    # Calculate Wiener gains, clamp between 0 and 1
    # g_s = 1 - (v_n / v_x)
    g_s = np.clip(1 - (v_n_est / (v_s_est + v_n_est + 1e-10)), 0, 1)
    
    # Calculate constant noise variance baseline (Eq 10) 
    snr_linear = 10**(target_snr_db / 10)
    sigma_n_sq = np.sum(v_s_est) / (V_x.size * snr_linear)
    
    # Compute Prewhitening Filter q(f,l) (Eq 14)
    q = np.sqrt(g_s**2 + (sigma_n_sq / (v_s_est + v_n_est + 1e-10)))
    
    # Apply filter and ISTFT
    X_white = q * X
    return librosa.istft(X_white)

from scipy.io import wavfile

def load_training_signal(folder_path : str) -> tuple[int, np.ndarray]:
    wav_patterns = [os.path.join(folder_path, "*.wav")]

    files = []
    for pat in wav_patterns:
        files.extend(glob.glob(pat))
    files = sorted(files)  

    datas = []
    fs = 0
    for file in files:
        Fs, data = wavfile.read(file)
        datas.append(data)
        fs = Fs
        
    datas = np.vstack(datas)
    datas = datas.astype(np.float32)
	
    return fs, datas