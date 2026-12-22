# NMR Quantum Information Processing Simulation

A code-driven, physics-based liquid-state NMR simulator in Python. Quantum
logic is translated into physical RF irradiation and free evolution under
chemical shifts, scalar couplings and configurable relaxation. The simulator
retains a spatial ensemble rather than silently applying ideal gates.

[Physics and API documentation](DOCUMENTATION.md) · [Short tutorial](TUTORIAL.md)

## Install and run

From the repository root (the directory containing `src/`):

```bash
python -m pip install -r requirements.txt
python main.py
```

Dependencies: NumPy, SciPy and Matplotlib; a modern browser for the standalone
HTML workbench. There is no web server. CPU operation does not require CuPy.
CUDA is optional (for example, install `cupy-cuda12x` for a compatible CUDA 12
installation and NVIDIA driver). See the solver guide below. Dense matrix exponentials are often
faster with a single BLAS thread for small spin systems:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python main.py
```

## Quick start

```python
import numpy as np
import src as nmr

ss = nmr.SpinSystem("H1", 9.4, [4.7], T1=2.0, T2=0.12)
sim = nmr.Simulator(ss, gate_amplitude=20000, spatial_points=1)
sim.rotation_pulse(0, np.pi/2, 20000, phase=np.pi/2)
data = sim.readout(500, 256, zero_fill=4, ppm=True)
nmr.visualization.plot_readout(data, channel="H1", ppm=True)
```

The system starts in physical thermal equilibrium. This example uses one
spatial region for uniform-sample spectroscopy. Use an adequately sampled
ensemble for gradients or field/RF inhomogeneity. `readout()` detects existing
transverse coherence; use a pulse or `observation_block()` explicitly if needed.

## Model and capabilities

- Spin-1/2 nuclei: H1, C13, N15, F19, P31 and Cd113. Arbitrary combinations
  and repeated species; chemical shifts define spin count. No fixed
  two-spins-per-species branch in the gate implementation.
- Weak scalar J coupling; signed gyromagnetic ratios; species-specific
  rotating-frame references. RF is applied physically to the whole system,
  including off-resonant spins.
- Thermal initialization, physical transition-selective pulse/gradient PPS
  preparation of computational-basis targets when feasible. No ideal reset.
- RX, RY, RZ, X, Y, Z, H, S, T, CX and CZ via finite pulse sequences.
- Constant-H Lindblad propagation (default), using dense, block-diagonal,
  sparse or matrix-free exponential methods without a time-splitting approximation.
  Optional Strang-split local relaxation or unitary evolution for comparison.
- Cached propagators, batched spatial evolution and reusable tomography
  acquisition maps; optional CUDA acceleration for supported operations.
- Spatial B0/B1 variation, transmitter amplitude/phase calibration errors,
  gradients, and complex receiver noise; separate species FIDs/spectra.
- Tomography from physically acquired FIDs and calibrated linear inversion,
  not a copy of the simulator state.
- Independently optional gate, pulse, density-matrix and Hamiltonian
  histories (off by default); standalone Matplotlib plots and numerical
  analysis, plus an offline light/dark workbench with pulse graph, matrices,
  spectra and tomography. No spectroscopy/tomography history.

## Program structure

```text
main.py / examples/             Experiment and circuit definitions
src/
  system.py                      SpinSystem, species, parameters and units
  operators.py                   Spin operators and tensor embedding
  hamiltonian.py                 Laboratory, rotating and transmitter frames
  evolution.py                   Cached propagators and relaxation
  lindblad.py                    Exact block, sparse and matrix-free solvers
  backend.py                     CPU/CUDA array and solver dispatch
  pulses.py                      RF, delay and gradient primitives
  gates.py                       Pulse-based gate decompositions
  state.py                       Thermal/PPS preparation and state analysis
  sequence.py                    Independent optional histories
  simulator.py                   Spatial ensemble and public API
  spectroscopy.py                FID, FFT and transition labels
  tomography.py                  Acquisition and linear reconstruction
  visualization.py               Plotting, numerical analysis and HTML export
  workbench.html                 Offline dashboard template (do not overwrite)
```

## Visualization

Use the standalone Python functions without a dashboard:

```python
from src import visualization as vis

vis.set_theme("dark")             # Optional; default is light
vis.plotmatrix(sim.rho)
vis.plot_readout(data, ppm=True)
vis.plot_spectrum(data, ppm=True, component="real")
vis.plot_bloch(sim)
print(vis.acquisition_info(data, ppm=True))
```

Plots show by default and return a Matplotlib Figure (the state animation
returns a Matplotlib FuncAnimation). Pass `show=False` for batch use,
`filename="plot.png"` to save, and `theme="light"` or `"dark"` to override the
global plotting theme. Close each blocking plot window to continue the script.
The numerical helpers return dictionaries or lists for further analysis.

History-dependent plots only require their relevant history keys. For example:

```python
sim = nmr.Simulator(ss, gate_amplitude=20000, spatial_points=1,
                    history={"gate": True, "pulse": True})
sim.H(0)
vis.plot_circuit(sim)
vis.plot_pulses(sim)
```

The original dashboard remains available with the same API. Keep
`src/workbench.html` next to `src/visualization.py`.

```python
vis.dashboard(sim, filename="nmr_workbench.html")
```

See [the visualization reference](DOCUMENTATION.md#9-visualization) for the
complete function list, input types, state conventions and history requirements.

## Exponential line broadening

```python
data = sim.readout(
    spectral_width=250,
    time_domain_points=512,
    zero_fill=4,
    line_broadening=1.0,  # Hz; default is 0, unwindowed spectrum
    channel="H1"
)
vis.plot_readout(data, channel="H1")
```

Line broadening multiplies the acquired FID by an exponential window before
the FFT. Each `ReadoutResult` retains `raw_fid` and `processed_fid`; four-item
unpacking still returns the raw FID. The spectrum
has reduced truncation ringing and usually lower displayed noise at the
cost of broader lines. This is signal processing, not additional physical
relaxation. Reprocess an existing FID with `spectroscopy.spectrum()` to
compare different line-broadening values without acquiring again.

Use the stored arrays directly, without repeating the readout or passing LB
again:

```python
vis.plot_readout(data, pre_broadening=True, post_broadening=True)
raw = data.raw_fid
processed = data.processed_fid
```

The default plot shows the processed FID and spectrum. Selecting both FID
flags displays separate raw/processed panels for each channel.

## Performance and solver selection

```python
ss = nmr.SpinSystem(["H1", "C13"], 9.4, [8.02, 79.19], T1=[9.9, 18.5], T2=[3.3, 0.3], evolution_mode=nmr.EVOLUTION_MODE.LINDBLAD, lindblad_solver=nmr.LINDBLAD_SOLVER.AUTO, device=nmr.DEVICE.CPU)
```

- `AUTO` selects a solver based on Hilbert dimension, diagonal structure and
  phase span. Use the default for general experiments.
- `DENSE` stores an augmented Liouville-space exponential; useful for small
  systems, but memory grows as 16^n.
- `BLOCK` exponentiates independent blocks for diagonal Hamiltonians (delays
  and gradients); it rejects a non-diagonal RF Hamiltonian.
- `SPARSE` and `MATRIX_FREE` compute exponential action without forming the
  full dense exponential; very large phase spans can remain slow.
- `device=nmr.DEVICE.CUDA` requires compatible CuPy and CUDA hardware.
  Sparse and matrix-free propagation fall back to CPU. Public states and
  readouts remain NumPy arrays. GPU speedups depend on workload and should
  be measured locally.

Automatic grouping, caching and batch operations preserve the same model.
Keep history disabled unless needed. Exact grouping cannot merge distinct
B0/relaxation models; tomography also distinguishes RF conditions. Use
`nmr.evolution.clear_propagator_cache()` for cold-cache timing. See
[capacity and limitations](DOCUMENTATION.md#10-capacity-and-known-limitations).

### Representative CPU timing

Measured on an Intel Xeon Platinum 8573C with one BLAS thread, as the
median of two runs per workload. The baseline is the earlier pulse-based
implementation before optimization, not the BASIC simulator. These are
wall-clock measurements with the same physical experiment settings.

| Workload | Earlier (s) | Optimized (s) | Speedup |
|---|---:|---:|---:|
| 5,120-point FID | 3.376 | 0.048 | 70.5× |
| 401-region H/C circuit | 6.592 | 0.018 | 366.2× |
| 201-region PPS + circuit, all histories | 6.466 | 1.204 | 5.4× |
| 5-region noisy tomography | 16.487 | 0.057 | 290.4× |
| 20-region noisy readout, 512 points | 6.267 | 0.115 | 54.4× |

The compared state deviations and complex FIDs agree to floating-point
precision. This is a workload-specific CPU result, not a GPU claim or a
guarantee for all experiments.

## Examples

Run from the repository root as modules. Keep the existing clean and noisy
directories, and add the optional heavy examples alongside them.

### Clean: relaxation retained; no added field/RF or receiver errors

| Command | Experiment |
|---|---|
| `python -m examples.clean.single_spin` | Thermal proton with a fully decaying FID and ppm spectrum |
| `python -m examples.clean.bell_state` | Physical PPS, Bell tomography, separate H1/C13 observations and long FIDs |
| `python -m examples.clean.homonuclear_selectivity` | Three protons, hard vs weak RF selectivity |
| `python -m examples.clean.pulse_sequence` | Executed circuit, refocusing pulses, Hamiltonian and population history |
| `python -m examples.clean.gradient_echo` | Spatial phase winding, rephasing and detection |
| `python -m examples.clean.tomography` | One-spin PPS tomography and reference comparison |
| `python -m examples.clean.workbench` | Original offline dashboard with long acquisitions |

### Noisy: additional nonidealities

| Command | Experiment |
|---|---|
| `python -m examples.noisy.noisy_readout` | Linear B0/B1 profiles, calibration errors, noisy spectroscopy |
| `python -m examples.noisy.bell_state` | Bell correlations with RF calibration errors, B1 variation and receiver noise |
| `python -m examples.noisy.line_broadening` | Compare two FFTs of the same noisy FID |

The Bell readouts use SW=150 Hz, covering the nominal ±107.5 Hz doublet.
The 5120-point proton acquisition spans 17.07 s (about 5.17 T2), while the
512-point carbon acquisition spans 1.71 s (about 5.69 T2). This allows the
FID envelopes to decay without relying on artificial broadening. The
clean and noisy Bell examples retain the existing physical PPS algorithm
and automatic spatial grid at a reduced gradient moment. The noisy Bell
example uses B1 rather than B0 variation so its long FIDs can use the
exact homogeneous-acquisition shortcut. Inhomogeneous tomography remains
expensive and is not run by that example.

Readout combines density matrices only for spatial regions with identical
free-evolution and detection parameters. This is mathematically equivalent
to evolving each region separately and averaging the signals. Distinct B0
offsets and relaxation parameters still require separate evolution.
All examples use default Lindblad evolution; "clean" does not imply ideal
gates, zero relaxation, or perfect spin selectivity.


### Heavy: larger computational workloads

| Command | Experiment |
|---|---|
| `python -m examples.heavy.large_spatial_bell` | 1,001 regions, PPS, Bell tomography and long FIDs |
| `python -m examples.heavy.noisy_tomography` | 101 distinct spatial models, receiver noise and tomography |
| `python -m examples.heavy.four_spin_tomography` | Four species, 81 settings and 255 coefficients |
| `python -m examples.heavy.six_spin_spectroscopy` | Six coupled protons and 4,096 FID samples |
| `python -m examples.heavy.solver_comparison` | Five-spin dense, sparse, matrix-free and automatic solver comparison |
| `python -m examples.heavy.gpu_validation` | Optional CPU/CUDA comparison; skips without CUDA |

These workloads are not guarantees of arbitrary-state preparation, selective
homonuclear gates or large-system tomography. Increase spatial, time and
spin resolution only after checking convergence and memory.
