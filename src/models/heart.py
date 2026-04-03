from math import ceil
from typing import Optional

import numpy as np

from .microphone import Microphone
from .valve import Valve
from ..utils.signal import butter_bandpass_zerophase

class Heart:
    """Simple forward model for multi-microphone heart sound recordings."""

    def __init__(self, speed_of_sound=60.0, fs=48000):
        self.valves = []
        self.speed_of_sound = speed_of_sound 
        self.fs = fs
            
    def randomize_params(self, base_valves):
        """
        Apply small random variations to valve parameters ONCE.
        All microphones will use this same randomized heartbeat.

        Parameters
        ----------
        base_valves : list[Valve]
            Base valve objects

        Returns
        -------
        new_valves : list[Valve]
            New Valve objects with randomized parameters
        """
        new_valves = []

        for v in base_valves:
            new_v = Valve(
                description=v.description,
                duration=v.duration * np.random.uniform(0.9, 1.1),
                frequency=v.frequency,          # keep fixed (or randomize later)
                gain=v.gain,                    # gain handled per mic later
                onset_delay=v.onset_delay * np.random.uniform(0.9, 1.1),
                source=v.source,                # same spatial location
                fs=v.fs,
                hidden=v.hidden,
            )
            new_valves.append(new_v)

        return new_valves

    def add_valve(self, valve: Valve) -> None:
        self.valves.append(valve)

    def simulate_recording_single_valve(self, duration : float = 10, bpm: int = 60):
        """
        Not actually used, purely for testing
        """
        valve = self.valves[0]

        num_samples = int(self.fs * duration)

        total_beats = ceil(bpm * duration / 60)
        
        valve_trigger_times_vector = np.linspace(0, duration, total_beats, endpoint=False)

        channel_data = np.zeros(num_samples)
        ## Loop over valve trigger times and add generated signals
        for trigger_time in valve_trigger_times_vector:
            _, sig_valve = valve.generate_single_event(total_duration_s=valve.duration)
            
            onset_sample = int(trigger_time * self.fs) ## Where the sound starts in the array
            end_sample = onset_sample + len(sig_valve) ## Where the sound ends 

            if end_sample > num_samples: ## Check if within bounds
                break
                
            channel_data[onset_sample:end_sample] += sig_valve[:num_samples - onset_sample]

        return channel_data

    def simulate_recording_all_valves(
        self,
        duration: float = 10,
        bpm: int = 60,
        microphones: Optional[list[Microphone]] = None,
    ) -> list[Microphone]:
        """
        Simulate the recording of all valves at given microphones over a specified duration and heart rate.

        Parameters
        ----------
        duration : float
            Total duration of the recording in seconds.
        bpm : int
            Heart rate in beats per minute.
        microphones : list[Microphone]
            List of Microphone objects representing sensor locations.
        
        Returns
        -------
        list[Microphone]
            List of Microphone objects with updated channel_data containing the simulated recordings.
        """
        
        microphones = [] if microphones is None else microphones

        num_samples = int(self.fs * duration)
        total_beats = ceil(bpm * duration / 60)
        valve_trigger_times_vector = np.linspace(0, duration, total_beats, endpoint=False)

        # Generate the full signal for each valve across the whole duration
        for valve in self.valves:
            valve.full_recording = np.zeros(num_samples)

            for trigger_time in valve_trigger_times_vector:
                # Using 5*duration to ensure the decay is captured
                _, sig_valve = valve.generate_single_event(total_duration_s=5*valve.duration, plot=False)
                
                onset_sample = int(trigger_time * self.fs)

                # Check bounds
                if onset_sample >= num_samples:
                    break

                # Add signal to the master track
                available_space = num_samples - onset_sample
                limit = min(len(sig_valve), available_space)
                valve.full_recording[onset_sample : onset_sample + limit] += sig_valve[:limit]

        # Put the master signals into each microphone
        for mic in microphones:
            mic_accumulation = np.zeros(num_samples)
            
            for valve in self.valves:
                # Calculate distance
                dx = valve.source.x - mic.x
                dy = valve.source.y - mic.y
                dz = valve.source.z - mic.z
                d_vm = np.sqrt(dx**2 + dy**2 + dz**2)
                d_vm = max(d_vm, 0.001) 

                # Calculate gain and propagation delay
                gain = 1.0 / d_vm
                prop_delay = d_vm / self.speed_of_sound
                delay_samples = int(prop_delay * self.fs)

                # Apply spatial shift and gain to the full recording
                shifted_valve_data = np.zeros(num_samples)
                if delay_samples >= num_samples:
                    continue

                shifted_valve_data[delay_samples:] = valve.full_recording[:num_samples - delay_samples]
                
                mic_accumulation += (shifted_valve_data * gain)
            
            ## Put data through bandpass filter 
            mic_accumulation = butter_bandpass_zerophase(
                signal=mic_accumulation,
                fs=self.fs,
                f_low=10,
                f_high=800,
                order=2
            )
            mic.channel_data = mic_accumulation

        return microphones
