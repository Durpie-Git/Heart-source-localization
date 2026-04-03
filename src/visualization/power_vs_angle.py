from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np


def _normalize(arr):
    arr_abs = np.abs(arr)
    max_val = np.max(arr_abs) if arr_abs.size else 0
    return arr_abs / max_val if max_val else arr_abs


def _plot_power_vs_angle_ax(ax, db, theta_deg, p_music, p_mvdr, title, disable_caption, bandwidth, freq_bin, expected_angles_deg=None):
    expected_angles = expected_angles_deg or []

    if db:
        ## Decibel scale
        ax.plot(theta_deg, 20*np.log10(_normalize(p_music)), label="Music", color='blue')
        ax.plot(theta_deg, 20*np.log10(_normalize(p_mvdr)), label="MVDR", color='green')
        ax.set_ylabel("20log10(Power)", fontsize=12)

    else:
        ax.plot(theta_deg, _normalize(p_music), label="Music", color='blue')
        ax.plot(theta_deg, _normalize(p_mvdr), label="MVDR", color='green')
        ax.set_ylabel("Power (Normalized)", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Angle [deg]", fontsize=12)
    ax.set_xlim(-90, 90)
    ax.set_xticks(np.arange(-90, 91, 15))
    ax.tick_params(axis='both', labelsize=11)
    ax.grid(True)

    for angle in expected_angles:
        ax.axvline(x=angle, color='red', linestyle='--', label='True Source' if angle == expected_angles[0] else "")

    ax.legend(fontsize=11, loc='upper right')

    textstr = "Bandwidth: {:.2f} Hz\nCentre Frequency: {} Hz".format(bandwidth, freq_bin)
    props = dict(boxstyle='round', facecolor='white', alpha=0.8)
    
    if not disable_caption:
        ax.text(0.03, 0.15, textstr, transform=ax.transAxes, fontsize=12,
            verticalalignment='top', bbox=props)


def plot_power_vs_angle(theta_deg, p_music, p_mvdr, title, bandwidth, freq_bin, expected_angles_deg=None, db=False):    
    fig, ax = plt.subplots()
    _plot_power_vs_angle_ax(ax, db, theta_deg, p_music, p_mvdr, title, bandwidth, freq_bin, expected_angles_deg)
    fig.tight_layout()
    plt.show()


def plot_power_vs_angle_pair(left, right, figsize=(12, 4), shared_title=None):
    """Plot two power-vs-angle charts side by side.

    Args:
        left: dict with keys theta_deg, p_music, p_mvdr, title, bandwidth, freq_bin, expected_angles_deg (optional).
        right: dict with same keys as left.
        figsize: tuple passed to plt.subplots.
        shared_title: optional figure-level title.
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=False)

    _plot_power_vs_angle_ax(
        axes[0],
        True,
        left['theta_deg'],
        left['p_music'],
        left['p_mvdr'],
        left['title'],
        left['disable_caption'],
        left['bandwidth'],
        left['freq_bin'],
        left.get('expected_angles_deg'),
    )

    _plot_power_vs_angle_ax(
        axes[1],
        False,
        right['theta_deg'],
        right['p_music'],
        right['p_mvdr'],
        right['title'],
        right['disable_caption'],
        right['bandwidth'],
        right['freq_bin'],
        right.get('expected_angles_deg'),
    )

    if shared_title:
        fig.suptitle(shared_title, fontsize=14)

    fig.tight_layout()
    plt.show()
