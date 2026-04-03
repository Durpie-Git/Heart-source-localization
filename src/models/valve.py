from typing import Optional
import numpy as np

from .source import Source

class Valve:
    def __init__(self, description="M", duration=0.020, frequency=150.0, 
                 gain=1.0, onset_delay=0.010, source=None, fs=48000, hidden=False):
        self.description = description
        self.duration = duration    # [s]
        self.frequency = frequency  # Resonance frequency [Hz]
        self.gain = gain
        self.onset_delay = onset_delay 
        self.fs = fs # Sampling frequency [Hz]
        self.hidden = hidden

        # Assign spatial location
        self.source = source if source else Source(0, 0, 0)
        self.data_signal = []

    def generate_single_event(self, total_duration_s=0.5, plot=False, onset_delay: Optional[float]=None):
        """
        Generates a realistic heart sound with an onset build-up and a decay with anti-causal and causal components.

        Parameters
        ----------
        total_duration_s : float
            Total duration of the generated signal in seconds.
        onset_delay : Optional[float]
            Specific onset delay for this event. If None, uses self.onset_delay.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Time vector and generated signal array.
        """

        onset_delay = self.onset_delay if onset_delay is None else onset_delay

        t = np.linspace(0, total_duration_s + onset_delay,
                        int(self.fs * (total_duration_s + onset_delay)), endpoint=False)
        t_shifted = t - onset_delay

        a = 1.0 / self.duration
        omega_0 = 2 * np.pi * self.frequency

        signal = np.zeros_like(t)

        # Anti-causal build-up (t in [-Tb, 0))
        Tb = 0.100  # 50 ms
        buildup_mask = (t_shifted < 0) & (t_shifted >= -Tb)
        tb = t_shifted[buildup_mask]              # tb in [-Tb, 0)
        buildup = np.exp(a * tb) * np.sin(omega_0 * tb)
        tau = tb + Tb
        w = np.sin(0.5 * np.pi * (tau / Tb))**2   
        buildup *= w
        signal[buildup_mask] = buildup

        # Causal decay (t >= 0)
        decay_mask = (t_shifted >= 0)
        td = t_shifted[decay_mask]
        decay = np.exp(-a * td) * np.sin(omega_0 * td)
        signal[decay_mask] = decay

        # Normalize + gain
        peak = np.max(np.abs(signal))
        if peak > 1e-12:
            signal = (signal / peak) * self.gain

        self.data_signal = signal
        if plot:
            import matplotlib.pyplot as plt

            plt.figure(figsize=(10, 4))
            plt.plot(t, signal)
            plt.title(f"Valve Event: {self.description}")
            plt.xlabel("Time [s]")
            plt.ylabel("Amplitude")
            plt.grid()
            plt.show()
        return t, signal
    
