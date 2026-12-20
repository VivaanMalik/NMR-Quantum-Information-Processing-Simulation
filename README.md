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
HTML workbench. There is no web server. Dense matrix exponentials are often
faster with a single BLAS thread for small spin systems:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python main.py
```

## Quick start

```python
import numpy as np
import src as nmr

ss = nmr.SpinSystem("H1", 9.4, [4.7], T1=2.0, T2=0.12)
sim = nmr.Simulator(ss, gate_amplitude=20000, spatial_points=1,
                    history={"pulse": True, "state": True})
sim.rotation_pulse(0, np.pi/2, 20000, phase=np.pi/2)
data = sim.readout(500, 256, zero_fill=4, ppm=True)
nmr.visualization.dashboard(sim, readout=data, acquisition_rho=sim.rho,
                            spectral_width=500, ppm=True,
                            filename="nmr_workbench.html")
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
- Exact constant-H Lindblad propagation (default); optional Strang-split
  local relaxation or unitary evolution for comparison.
- Spatial B0/B1 variation, transmitter amplitude/phase calibration errors,
  gradients, and complex receiver noise; separate species FIDs/spectra.
- Tomography from physically acquired FIDs and calibrated linear inversion,
  not a copy of the simulator state.
- Independently optional gate, pulse, density-matrix and Hamiltonian
  histories (off by default); offline light/dark workbench with pulse
  graph, matrices, spectra and tomography. No spectroscopy/tomography history.

## Program structure

```text
main.py / examples/             Experiment and circuit definitions
test.py                          Validation runner and capability sweeps
gamma_reference.npz              Archived matched-model GAMMA references
src/
  system.py                      SpinSystem, species, parameters and units
  operators.py                   Spin operators and tensor embedding
  hamiltonian.py                 Laboratory, rotating and transmitter frames
  evolution.py                   Propagators and relaxation
  pulses.py                      RF, delay and gradient primitives
  gates.py                       Pulse-based gate decompositions
  state.py                       Thermal/PPS preparation and state analysis
  sequence.py                    Independent optional histories
  simulator.py                   Spatial ensemble and public API
  spectroscopy.py                FID, FFT and transition labels
  tomography.py                  Acquisition and linear reconstruction
  visualization.py               Matrix plot and HTML export
  workbench.html                 Offline dashboard template (do not overwrite)
```

## Examples

Extract the `examples/` folder into the root. Each is independent.

| Command | Experiment |
|---|---|
| `python -m examples.single_spin` | Thermal proton, RF excitation, FID and ppm spectrum |
| `python -m examples.bell_state` | Physical H1–C13 PPS, H–CX, tomography and workbench |
| `python -m examples.homonuclear_selectivity` | Three H1 spins, comparison of hard and weak RF |

The Bell example explicitly selects the optional exponential approximation for
speed; switch to `"lindblad"` for exact piecewise-constant propagation and
expect longer computation. See `main.py` for the larger Lindblad demo.

## Tests and limitations

Keep `test.py` and `gamma_reference.npz` in the project root.

```bash
python test.py
python test.py --quick
python test.py --section limits --max-spins 5
python test.py --section gamma
```

The full profile checks analytic physics, independent ODE propagation,
64 archived GAMMA numerical scenarios, history combinations, spectroscopy,
tomography, workbench export, PPS and spin-count/addressability sweeps.
It writes `validation_results.json` incrementally. PASS/FAIL is a correctness
check; MEASURED/LIMIT characterizes capabilities, including known poor gate
selectivity. SKIP means a case was not executed. A nonzero process exit means
at least one correctness failure (or no selected tests).

**Important:** simulation agreement with a matched GAMMA model is not
experimental validation and is not a claim of ideal QIP fidelity. A broad RF
pulse on homonuclear spins can rotate all same-species spins; PPS may fail
when transition frequencies overlap; tomography can be rank-deficient.
The Hamiltonian uses weak-coupling IzIz, not general strong coupling.
Computation grows exponentially with spin count and spatial regions.
The default full test sweep is bounded at five spins (exact dense tests
through five, three-spin tomography, PPS through four); this is a resource
budget, not a hard simulator cutoff. See the documentation for the model
assumptions and interpreting test output.
