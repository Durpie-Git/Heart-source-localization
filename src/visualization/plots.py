import numpy as np
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import math

from ..models.microphone import Microphone
from ..models.valve import Valve 

def heatmap_with_tk(
    positions: np.ndarray,
    power: np.ndarray,
    microphones: list[Microphone],
    valves: list[Valve],
    initial_z: float = 0.0,
) -> float:
    """Open a Tkinter UI that lets you set z and view the heatmap.

    Returns the last z that was rendered. Falls back to initial_z if Tkinter is not available.
    """
    try:
        import tkinter as tk
        from tkinter import ttk
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    except Exception:
        return initial_z

    state = {"z": initial_z}
    # Determine slider range from provided positions
    try:
        z_vals = positions[2, :]
        z_min = float(np.min(z_vals))
        z_max = float(np.max(z_vals))
        if not np.isfinite(z_min) or not np.isfinite(z_max) or z_min == z_max:
            raise ValueError
    except Exception:
        raise ValueError("Could not determine z range from positions.")

    def render(fig_frame: tk.Frame, z_val: float):
        # Clear previous widgets in the frame
        for child in fig_frame.winfo_children():
            child.destroy()

        fig = generate_heatmap_figure(
            positions=positions,
            power=power,
            microphones=microphones,
            valves=valves,
            z=z_val,
        )
        canvas = FigureCanvasTkAgg(fig, master=fig_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def on_apply():
        try:
            z_val = float(entry.get())
            state["z"] = z_val
        except ValueError:
            z_val = state["z"]
        render(fig_frame, z_val)

    root = tk.Tk()
    root.title("Heatmap Viewer")

    control = ttk.Frame(root)
    control.pack(side="top", fill="x", padx=8, pady=8)

    ttk.Label(control, text="z (meters):").pack(side="left")
    entry = ttk.Entry(control, width=10)
    entry.insert(0, str(initial_z))
    entry.pack(side="left", padx=4)
    # Update on Enter key
    entry.bind("<Return>", lambda e: on_apply())

    # Slider synced with entry
    z_var = tk.DoubleVar(value=initial_z)

    def on_slide(value: str):
        try:
            val_f = float(value)
        except ValueError:
            val_f = state["z"]
        entry.delete(0, tk.END)
        entry.insert(0, f"{val_f:.2f}")

    slider = ttk.Scale(control, from_=z_min, to=z_max, orient="horizontal", variable=z_var, command=on_slide)
    slider.pack(side="left", fill="x", expand=True, padx=8)

    apply_btn = ttk.Button(control, text="Apply", command=on_apply)
    apply_btn.pack(side="left", padx=4)

    slider.bind("<ButtonRelease-1>", lambda e: on_apply())

    fig_frame = ttk.Frame(root)
    fig_frame.pack(side="top", fill="both", expand=True)

    # Initial render
    render(fig_frame, initial_z)

    def on_close():
        root.quit()      # exits mainloop
        root.destroy()   # destroys window

    root.protocol("WM_DELETE_WINDOW", on_close)

    root.mainloop()
    return state["z"]

def generate_heatmap_figure(
                positions: np.ndarray,
                power: np.ndarray,
                microphones : list[Microphone],
                valves: list[Valve],
                title : str = "",
                centre_frequency: float = 0.0,
                bandwidth: float = 0.0,
            ) -> Figure:
    """Plot a heatmap of the power over the xy-plane at a given z plane.

    Parameters
    ----------
    positions : np.ndarray
        (3, N) array of 3D positions corresponding to the power values.
    power : numpy.ndarray
        Power values for each position.
    microphones : list[Microphone]
        List of microphones to overlay on the plot.
    valves : list[Valve]
        List of valves to overlay on the plot.
    title : str
        Title of the plot.
    centre_frequency : float
        Centre frequency of the analysis.
    bandwidth : float
        Bandwidth of the analysis.
    Returns
    -------
    fig : Figure
        Matplotlib Figure object containing the heatmap.
    """
    ## Font size
    colorbar_fontsize = 14
    colorbar_ticksize = 12
    scientific_notattion_fontsize = 12
    axis_ticklabel_fontsize = 12
    valve_annotation_fontsize = 11
    legend_fontsize = 12
    textbox_fontsize = 14
    axis_label_fontsize = 14
    title_fontsize = 16

    x_vals = positions[0, :]
    y_vals = positions[1, :]
    power_vals = power        

    fig, ax = plt.subplots()
    if len(x_vals) > 0:
        contour = ax.tricontourf(x_vals, y_vals, power_vals, levels=100, cmap='plasma')

        fmt = ticker.ScalarFormatter(useMathText=True)
        fmt.set_scientific(True) 
        fmt.set_powerlimits((-2, 2))

        max_power = np.max(np.abs(power_vals))
        if max_power == 0:
            oom = 0
        else:
            oom = int(math.floor(math.log10(max_power)))

        def custom_fmt(x, pos):
            return f'{x / (10**oom):.2f}'

        cbar = fig.colorbar(
            contour, 
            ax=ax, 
            label='Power', 
            format=ticker.FuncFormatter(custom_fmt)
        )
        cbar.set_label('Power', fontsize=colorbar_fontsize) 
        
        cbar.ax.tick_params(labelsize=colorbar_ticksize)
        cbar.ax.text(
            0.0, 1.02, 
            f'$\\times 10^{{{oom}}}$', 
            transform=cbar.ax.transAxes, 
            ha='left', va='bottom', fontsize=scientific_notattion_fontsize
        )

        x_min, x_max = float(np.min(x_vals)), float(np.max(x_vals))
        y_min, y_max = float(np.min(y_vals)), float(np.max(y_vals))
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)

        # Set ticks in 0.025 m steps for both axes
        try:
            xticks = np.arange(x_min, x_max + 1e-9, 0.05)
            yticks = np.arange(y_min, y_max + 1e-9, 0.05)
            ax.set_xticks(xticks)
            ax.set_yticks(yticks)
        except Exception:
            # Fallback: do nothing if tick generation fails
            pass

    ax.tick_params(axis='both', which='major', labelsize=axis_ticklabel_fontsize)

    # Overlay microphone and source locations at this z-plane
    mic_x = [mic.x for mic in microphones]
    mic_y = [mic.y for mic in microphones]
    if mic_x:
        ax.scatter(mic_x, mic_y, marker='^', color='white', label='Microphones')

    # Plot visible valves (sources) as a single scatter so they appear in the legend
    visible_valves = [v for v in valves if not v.hidden]
    if visible_valves:
        vx = [v.source.x for v in visible_valves]
        vy = [v.source.y for v in visible_valves]
        ax.scatter(vx, vy, marker='2', color='red', edgecolors='darkred', linewidth=1, s=100, label='Valve')
        # Annotate each source
        for valve in visible_valves:
            x_offset = -0.02 if valve.source.x < 0 else 0.06
            ax.text(valve.source.x + x_offset, valve.source.y, valve.description, fontsize=valve_annotation_fontsize, ha='center', bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

    ## Plot peaks
    min_peak_distance = 0.04  # meters
    threshold = np.max(power_vals) * 0.9
    
    # Get indices of points above threshold
    candidate_indices = np.where(power_vals >= threshold)[0]
    
    # Sort candidates by power (descending)
    sorted_indices = candidate_indices[np.argsort(power_vals[candidate_indices])[::-1]]
    
    final_peak_indices = []
    
    while len(sorted_indices) > 0:
        current_idx = sorted_indices[0]
        final_peak_indices.append(current_idx)
        
        # Get coordinates of the current peak
        curr_x = x_vals[current_idx]
        curr_y = y_vals[current_idx]
        
        # Find distance from this peak to all remaining 
        rem_x = x_vals[sorted_indices]
        rem_y = y_vals[sorted_indices]
        dists = np.sqrt((rem_x - curr_x)**2 + (rem_y - curr_y)**2)
        
        # Keep only points that are far enough away
        # dists > min_peak_distance will include the current point (dist=0) as False, removing it
        sorted_indices = sorted_indices[dists > min_peak_distance]

    final_peak_indices = np.array(final_peak_indices, dtype=int)

    if len(final_peak_indices) > 0:
        ax.scatter(x_vals[final_peak_indices], y_vals[final_peak_indices], 
                   marker='x', color='yellow', s=50, label='Estimated valve')
    
    # Show legend for microphones and sources
    ax.legend(loc='upper right', framealpha=0.8, fontsize=legend_fontsize)

    textstr = f"Centre Frequency: {centre_frequency:.2f} Hz\nBandwidth: {bandwidth:.2f} Hz"
    props = dict(boxstyle='round', facecolor='white', alpha=0.8)

    ax.text(0.03, 0.13, textstr, transform=ax.transAxes, fontsize=textbox_fontsize ,
        verticalalignment='top', bbox=props)

    ax.set_xlabel('x (m)', fontsize=axis_label_fontsize)
    ax.set_ylabel('y (m)', fontsize=axis_label_fontsize)
    ax.set_title(title, fontsize=title_fontsize)
    ax.axis('equal')

    return fig
