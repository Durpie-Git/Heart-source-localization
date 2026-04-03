"""Public demo entrypoint for Heart Sound Source Localization."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from src.algorithms.beamforming import music, mvdr
from src.models.heart import Heart
from src.models.microphone import Microphone
from src.models.source import Source
from src.models.valve import Valve
from src.utils.segmentation import detect_energy_peaks, pair_heart_sound_peaks, shannon_energy_envelope
from src.utils.signal import compute_covariance_matrix
from src.utils.sampling import generate_xyz_points
from src.visualization.plots import generate_heatmap_figure


def build_microphone_array(fs: int) -> list[Microphone]:
    """Create a compact six-microphone planar array."""
    coordinates = [
        (-0.025, -0.05, 0.0),
        (-0.025, 0.00, 0.0),
        (-0.025, 0.05, 0.0),
        (0.025, -0.05, 0.0),
        (0.025, 0.00, 0.0),
        (0.025, 0.05, 0.0),
    ]
    return [
        Microphone(x=x, y=y, z=z, channel_data=None, sample_rate=fs, description=f"Mic {index + 1}")
        for index, (x, y, z) in enumerate(coordinates)
    ]


def build_demo_heart(speed_of_sound: float, fs: int) -> Heart:
    """Construct a simple multi-source heart sound model."""
    heart = Heart(speed_of_sound=speed_of_sound, fs=fs)
    heart.add_valve(Valve("Mitral", 0.02, 55.0, 1.0, 0.010, Source(x=0.014, y=0.0065, z=0.0600)))
    heart.add_valve(Valve("Tricuspid", 0.02, 150.0, 0.5, 0.040, Source(x=-0.041, y=-0.0043, z=0.0550)))
    heart.add_valve(Valve("Aortic", 0.02, 60.0, 0.5, 0.300, Source(x=0.005, y=0.0100, z=0.0360)))
    heart.add_valve(Valve("Pulmonic", 0.02, 35.0, 0.4, 0.330, Source(x=-0.011, y=0.0150, z=0.0450)))
    return heart


def simulate_multichannel_recording(duration_s: float, bpm: int, speed_of_sound: float, fs: int) -> tuple[list[Microphone], np.ndarray, list[Valve]]:
    """Run the forward model and collect stacked channel data."""
    microphones = build_microphone_array(fs)
    heart = build_demo_heart(speed_of_sound=speed_of_sound, fs=fs)
    microphones = heart.simulate_recording_all_valves(duration=duration_s, bpm=bpm, microphones=microphones)
    signal = np.vstack([np.asarray(mic.channel_data) for mic in microphones if mic.channel_data is not None])
    return microphones, signal, heart.valves


st.set_page_config(page_title="Heart Sound Source Localization", layout="wide")

st.title("Heart Sound Source Localization")
st.write(
    "Simulation-first demo for multi-microphone heart sound localization using "
    "narrowband covariance estimation and classical beamforming."
)

with st.sidebar:
    st.header("Demo Controls")
    algorithm = st.radio("Spatial spectrum", ("MUSIC", "MVDR"), index=0)
    estimated_sources = st.slider("Estimated sources (Q)", min_value=1, max_value=4, value=2, step=1)
    centre_frequency = st.slider("Centre frequency (Hz)", min_value=20.0, max_value=350.0, value=150.0, step=5.0)
    speed_of_sound = st.slider("Propagation speed (m/s)", min_value=30.0, max_value=343.0, value=60.0, step=1.0)
    bpm = st.slider("Heart rate (BPM)", min_value=45, max_value=150, value=75, step=5)
    duration_s = st.slider("Simulation duration (s)", min_value=4, max_value=20, value=10, step=1)
    nperseg = st.select_slider("STFT window", options=[256, 512, 1024, 2048], value=1024)
    z_plane_cm = st.slider("Visualization plane (cm)", min_value=1.0, max_value=12.0, value=6.0, step=0.5)
    grid_points = st.select_slider("Grid density", options=[60, 80, 100, 120], value=100)
    show_signal_analysis = st.toggle("Show signal analysis", value=True)

fs = 48_000
microphones, signal, valves = simulate_multichannel_recording(
    duration_s=duration_s,
    bpm=bpm,
    speed_of_sound=speed_of_sound,
    fs=fs,
)

rx, _, selected_frequency = compute_covariance_matrix(
    fs=fs,
    signal=signal,
    nperseg=nperseg,
    target_freq=centre_frequency,
)

xyz_points = generate_xyz_points(
    x_range=np.linspace(-0.1, 0.1, grid_points),
    y_range=np.linspace(-0.1, 0.1, grid_points),
    z_range=np.array([z_plane_cm / 100.0]),
)

if algorithm == "MUSIC":
    power = music(
        Rx=rx,
        Q=estimated_sources,
        microphones=microphones,
        xyz_points=xyz_points,
        v=speed_of_sound,
        f0=centre_frequency,
    )
else:
    power = mvdr(
        Rx=rx,
        microphones=microphones,
        xyz_points=xyz_points,
        v=speed_of_sound,
        f0=centre_frequency,
    )

heatmap = generate_heatmap_figure(
    positions=xyz_points,
    power=power,
    microphones=microphones,
    valves=valves,
    title=f"{algorithm} spectrum on z = {z_plane_cm / 100.0:.3f} m",
    centre_frequency=selected_frequency,
    bandwidth=fs / nperseg,
)

summary_col, metrics_col = st.columns([3, 2])
with summary_col:
    st.pyplot(heatmap, clear_figure=True)
with metrics_col:
    st.subheader("Run Summary")
    st.markdown(
        f"""
        - Selected frequency bin: `{selected_frequency:.2f} Hz`
        - Spectral bandwidth: `{fs / nperseg:.2f} Hz`
        - Microphones: `{len(microphones)}`
        - Estimated sources: `{estimated_sources}`
        - Matrix rank: `{int(np.linalg.matrix_rank(rx))}`
        - Strongest response: `{float(np.max(power)):.3e}`
        """
    )
    st.caption("This demo uses a simple analytic heart-sound forward model rather than bundled recordings.")

if show_signal_analysis:
    st.subheader("Signal Analysis")
    preview = signal[0]
    envelope, time_axis, env_fs = shannon_energy_envelope(preview, fs=fs)
    peaks, _ = detect_energy_peaks(envelope, env_fs)
    peak_pairs = pair_heart_sound_peaks(peaks, env_fs)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=False)
    waveform_time = np.arange(len(preview)) / fs
    axes[0].plot(waveform_time, preview, color="#004f63", linewidth=1.0)
    axes[0].set_title("Simulated microphone waveform")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")

    axes[1].plot(time_axis, envelope, color="#a33b20", linewidth=1.2, label="Shannon energy envelope")
    if peaks.size:
        axes[1].scatter(time_axis[peaks], envelope[peaks], color="#113f67", s=18, label="Detected peaks")
    if peak_pairs.s1_peaks.size:
        axes[1].scatter(time_axis[peak_pairs.s1_peaks], envelope[peak_pairs.s1_peaks], color="#0f9d58", s=28, label="Paired peak A")
    if peak_pairs.s2_peaks.size:
        axes[1].scatter(time_axis[peak_pairs.s2_peaks], envelope[peak_pairs.s2_peaks], color="#db4437", s=28, label="Paired peak B")
    axes[1].set_title("Envelope extraction and transient pairing")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Normalized energy")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    st.caption(f"Envelope quality score: {peak_pairs.quality_score:.2f}")
