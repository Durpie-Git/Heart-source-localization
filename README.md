# Heart Sound Source Localization

Heart Sound Source Localization is a Python project for simulating and localizing acoustic heart-sound sources with a small microphone array. The cleaned public version focuses on reusable signal-processing code, narrowband spatial spectrum estimation, and a simulation-first demo that runs without bundled private recordings or course material.

This repository is a portfolio-oriented rewrite of a larger academic project. It keeps the engineering work and removes institution-specific framing, submission artifacts, and unverified data assets.

## Overview

The project models valve-like acoustic events in 3D space, propagates them to a multi-microphone array, computes a covariance matrix around a target frequency, and estimates source locations with classical beamforming methods. A small Streamlit app provides an interactive way to inspect the simulated localization map and a matching envelope-based signal analysis view.

## Key Technical Features

- Analytic multi-source heart-sound simulation with propagation delay and distance-based attenuation
- Narrowband covariance estimation from multi-channel signals
- MUSIC and MVDR spatial spectrum estimation on a configurable 2D scan plane
- Shannon-energy envelope extraction for transient analysis
- Optional spectral prewhitening utilities for user-supplied basis matrices
- Matplotlib-based localization heatmaps with estimated peak markers

## Methods And Algorithms

- Zero-phase Butterworth filtering for waveform conditioning
- Downsampled Shannon-energy envelope extraction
- Peak pairing heuristics for recurring transient events
- Steering-vector construction for a planar microphone array
- Sample covariance estimation at a selected STFT frequency bin
- MUSIC pseudo-spectrum evaluation
- MVDR power spectrum evaluation
- NMF-based prewhitening helpers for experiments with noisy signals

## Architecture

The supported public workflow is:

1. Generate synthetic heart-sound events from a small set of valve-like sources.
2. Simulate multi-microphone recordings with propagation delays and attenuation.
3. Compute a narrowband covariance matrix around a user-selected centre frequency.
4. Evaluate a spatial spectrum with MUSIC or MVDR over a 2D grid.
5. Visualize the response map and inspect one channel with envelope extraction.

Core modules:

- `src/models`: forward model objects such as `Heart`, `Valve`, `Microphone`, and `Source`
- `src/algorithms`: beamforming and optional prewhitening routines
- `src/utils`: sampling, signal analysis, simulation helpers, and cleaned segmentation utilities
- `src/visualization`: heatmap and spectrum plotting utilities
- `app.py`: supported public demo entrypoint

## Challenges And Trade-Offs

- The public version intentionally excludes bundled recordings and training assets to keep the repository safe to publish.
- The default demo is simulation-first, which improves reproducibility but is not a substitute for real-world validation.
- MUSIC can produce sharper peaks than MVDR, but it requires an estimated source count.
- Prewhitening remains in the codebase as an experimental capability, but this repo does not include pre-trained basis matrices.

## Results And Evaluation

The included demo is intended as a qualitative inspection tool rather than a benchmark suite. It can show:

- how the spatial spectrum changes with frequency and propagation speed
- whether the covariance matrix remains full-rank enough for subspace methods
- whether transient envelope extraction produces repeatable candidate events

TODO:

- Add reproducible quantitative localization error metrics for synthetic scenarios
- Add side-by-side comparisons between raw and prewhitened spectra when redistributable evaluation inputs are available
- Add real-recording validation only after confirming asset provenance and publication rights

## Repository Structure

```text
.
├── app.py
├── README.md
├── PUBLICATION_AUDIT.md
├── PORTFOLIO_PUBLISHING_PLAN.md
├── LICENSE_NOTE.md
├── requirements.txt
└── src
    ├── algorithms
    ├── models
    ├── utils
    └── visualization
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

If your environment uses `py` on Windows:

```bash
py -m venv .venv
```

## Usage

Run the public demo:

```bash
streamlit run app.py
```

What the demo does:

- simulates a six-microphone planar array
- synthesizes valve-like events at several 3D source locations
- computes a narrowband covariance matrix around a chosen frequency
- displays a MUSIC or MVDR heatmap
- shows one microphone waveform with a Shannon-energy envelope analysis

You can also import the core modules directly in your own experiments:

```python
from src.algorithms.beamforming import music, mvdr
from src.utils.signal import compute_covariance_matrix
from src.utils.segmentation import shannon_energy_envelope
```

## Limitations

- No recordings, datasets, or training matrices are bundled in this public version.
- The supported demo uses synthetic data only.
- The current repo does not ship a benchmark harness or automated evaluation report.
- Some research-stage utilities were intentionally removed or quarantined to avoid publishing ambiguous or course-shaped material.

## What I Learned

- How array geometry, propagation assumptions, and covariance quality interact in practical beamforming workflows
- How envelope extraction and transient pairing can support higher-level localization pipelines
- How quickly experimental code accumulates hidden publication risks such as machine-specific paths, private assets, and assignment-shaped scaffolding
- How to reframe a larger academic build into a cleaner engineering artifact with a narrower, more defensible public interface

## Publication Note

This repository is a cleaned, portfolio-oriented version of a larger academic codebase. It removes institution-specific context and excludes materials whose redistribution rights or ownership are not fully clear from the repository history alone.

## License Status

No open-source license has been finalized for this public rewrite yet. See `LICENSE_NOTE.md` before publishing or accepting contributions.
