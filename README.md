# NMR Quantum Information Processing Simulation

A physics-based simulator for liquid-state Nuclear Magnetic Resonance (NMR) and
Quantum Information Processing (QIP), written in Python using NumPy and SciPy.

Rather than applying ideal quantum gate matrices to the simulated state, the
simulator constructs physical RF pulse sequences, scalar-coupling interactions
and free-evolution delays. Quantum circuits can be inspected both as logical
operations and as NMR experiments with complex FIDs and spectroscopic readout.

[![Architecture diagram](https://gitdiagram.com/diagram-badge.svg)](https://gitdiagram.com/vivaanmalik/nmr-quantum-information-processing-simulation?utm_source=readme&utm_medium=badge)

**[Documentation](DOCUMENTATION.md) · [Tutorial](TUTORIAL.md)**

## Features

- Homonuclear and heteronuclear spin-1/2 systems with configurable chemical
  shifts, static field, temperature, J-couplings and spin-dependent T1/T2.
- Thermal, pure, pseudo-pure and custom density matrices; simulated temporal
  averaging for physical pseudo-pure state preparation.
- Selective and nonselective RF pulses, refocusing and physical RX, RY, RZ,
  X, Y, Z, H, S, T, CX and CZ gate implementations.
- Unitary, exponential and Lindblad evolution modes.
- Independent nuclear-species FIDs and spectra, FFT, zero-filling, phase
  correction and frequency/ppm axes.
- Optional state-preserving readout pulses for estimating computational-basis
  populations from resolved spectroscopic signals.
- An offline interactive dashboard with logical circuits, pulse sequences,
  effective and physical density matrices, Bloch vectors, state-specific
  fidelity, synthetic shots, peak assignments and downloadable plots/data.
- Pulse, gate, Hamiltonian and acquisition histories, with pulse-sequence
  export and replay.

## Installation

```bash
git clone https://github.com/VivaanMalik/NMR-Quantum-Information-Processing-Simulation.git
cd NMR-Quantum-Information-Processing-Simulation
python -m pip install -r requirements.txt
```

Use the same Python interpreter to install dependencies and run the scripts.
The current simulation and dashboard require NumPy, SciPy and a modern web
browser. No server or Streamlit application is needed.

## Quick start

The supplied `main.py` is a starting point for an NMR experiment. Edit it to
define your own spin system and circuit. The following creates a Bell state in
an illustrative two-spin H1–C13 system, using the relaxation-free mode to
focus on the quantum logic.

```python
import src as nmr

ss = nmr.SpinSystem(
    species=[nmr.NUCLEI_SPECIES.H1, nmr.NUCLEI_SPECIES.C13],
    B0=9.4,
    chemical_shifts=[8.02, 79.19],
    T1=[9.9, 18.5],
    T2=[3.3, 0.3],
    evolution_mode=nmr.EVOLUTION_MODE.UNITARY,
)
ss.add_coupling(0, 1, 215)

sim = nmr.Simulator(
    ss, initialization=nmr.INITIALIZATION_MODE.PSEUDO_PURE, bitstring="00"
)
sim.H(0)
sim.CX(0, 1)

print(sim.rho_eff)
print(sim.probabilities())

sim.readout(
    spectral_width=500,
    time_domain_points=1024,
    zero_fill=2,
    ppm=True,
    excite=True,
)
nmr.visualization.dashboard(sim, filename="results/bell.html")
```

Run from the repository root:

```bash
python main.py
```

### Public constants

The following constants are exported at the package level; their string
equivalents also remain supported.

| Constant class | Available values |
| --- | --- |
| `nmr.NUCLEI_SPECIES` | `H1`, `C13`, `N15`, `F19`, `P31`, `Cd113` |
| `nmr.EVOLUTION_MODE` | `UNITARY`, `EXPONENTIAL`, `LINDBLAD` |
| `nmr.INITIALIZATION_MODE` | `THERMAL`, `PURE`, `PSEUDO_PURE`, `CUSTOM` |

### Readout and visualization

The readout defaults to all available nuclear channels. `excite=True` applies
an independent 90° Y readout pulse on a copy of the circuit's output for each
channel. It does not overwrite the final state or add a gate to the logical
circuit. Without excitation, existing transverse coherence is acquired directly.
Use excitation for computational-basis population readout; omit it when your
pulse sequence already created the transverse signal you intend to detect.

A single-channel acquisition returns `(times, fid, frequencies, spectrum)`.
A multi-species acquisition with no explicit channel returns a dictionary of
these tuples, keyed by species:

```python
readouts = sim.readout(500, 1024, 2, ppm=True, excite=True)
for channel, (times, fid, frequencies, spectrum) in readouts.items():
    print(channel, fid[0])
```

The example above assumes a multi-species system. To acquire just one
species, specify `channel="H1"` and unpack the returned tuple directly.
The spectral width is the **half-width** in Hz: the dwell time is
`1 / (2 * spectral_width)`. Make sure all relevant lines fit within the
receiver bandwidth to avoid aliasing.

The dashboard uses the latest recorded acquisition for each channel when no
readout is explicitly passed. It writes a self-contained HTML file and opens
it in your browser; use `open_browser=False` to save without opening.

The example uses idealized direct PPS initialization and no relaxation.
All pulses still have finite duration. Choose `nmr.EVOLUTION_MODE.EXPONENTIAL`
or `nmr.EVOLUTION_MODE.LINDBLAD` to include relaxation.

## What does the output mean?

| Output | Interpretation |
| --- | --- |
| Effective density matrix | Polarization-rescaled logical-state representation calculated inside the simulator |
| Physical density matrix | The simulated ensemble density matrix, including its maximally mixed contribution |
| Computed probabilities | Diagonal entries of a valid logical density matrix |
| NMR population estimate | Estimated by fitting acquired complex FIDs, using modeled transition frequencies and the simulator reference polarization |
| Synthetic shots | Random samples drawn from computed probabilities, not NMR measurements |
| Spectrum | Complex Fourier transform of detected ensemble transverse magnetization |

The Overview separates theoretical output (directly calculated from
`sim.rho_eff`) from population estimates calculated from the readout signal.
The latter fits signed complex FID amplitudes and solves population
differences together with normalization. It uses the same polarization
rescaling for thermal and pseudo-pure initialization. It does not perform
an independent experimental calibration scan. If the effective diagonal
contains negative or out-of-range values, the dashboard displays signed
estimates rather than treating them as probabilities.

For example, a single proton at thermal equilibrium has nearly equal
physical populations, but its polarization-rescaled state is approximately
the logical basis state |0⟩. In a multi-spin thermal state the rescaled
matrix may instead be nonphysical; this is not an error in the underlying
thermal density matrix.

A resolved NMR line can encode a population difference after excitation.
NMR detection does **not** directly return bitstrings; population readout
cannot by itself distinguish a coherent Bell state from a mixture with the
same basis populations. When no acquisition has been performed, the dashboard
can still display the theoretical state and circuit, but it cannot infer an
experimental outcome. See the
[readout interpretation](DOCUMENTATION.md#spectroscopic-interpretation) for the
mathematics and limitations.

## Learn by example

Run the examples from the repository root with `python -m examples.<module>`.
Each is a small, self-contained experiment using the public API, and each
produces at least one FID, spectrum and dashboard.

| Order | Example | Learn |
| --- | --- | --- |
| 1 | [thermal_equilibrium](examples/thermal_equilibrium.py) | SpinSystem, initialization, first FID |
| 2 | [j_spectroscopy](examples/j_spectroscopy.py) | Chemical shifts and J-splitting |
| 3 | [heteronuclear_spectroscopy](examples/heteronuclear_spectroscopy.py) | All-channel acquisition |
| 4 | [selective_excitation](examples/selective_excitation.py) | Targeting a spin within one channel |
| 5 | [off_resonance_excitation](examples/off_resonance_excitation.py) | Raw RF pulse parameters |
| 6 | [inversion_recovery](examples/inversion_recovery.py) | T1 evolution and delays |
| 7 | [t2_relaxation](examples/t2_relaxation.py) | T2 and evolution-mode comparison |
| 8 | [spin_echo](examples/spin_echo.py) | Chemical-shift refocusing |
| 9 | [pseudo_pure](examples/pseudo_pure.py) | Initialization and temporal averaging |
| 10 | [quantum_gates](examples/quantum_gates.py) | Gate-based circuits and logical output |
| 11 | [bell_state](examples/bell_state.py) | Two-qubit circuits and population estimates |
| 12 (optional) | [ghz_state](examples/ghz_state.py) | Three-spin quantum circuits |
| 13 (optional) | [coherent_teleportation](examples/coherent_teleportation.py) | Reduced states and coherent teleportation |

```bash
python -m examples.thermal_equilibrium
python -m examples.heteronuclear_spectroscopy
python -m examples.bell_state
```

Example dashboards are saved under `examples/results/`. Experiments comparing
several conditions produce separate dashboards. The
[tutorial](TUTORIAL.md) explains what to change and what to look for.

## Architecture

[![Architecture diagram of the simulator](https://gitdiagram.com/vivaanmalik/nmr-quantum-information-processing-simulation/diagram.png)](https://gitdiagram.com/vivaanmalik/nmr-quantum-information-processing-simulation?utm_source=readme&utm_medium=picture)

| Module | Responsibility |
| --- | --- |
| `system.py` | Nuclear parameters, channels, resonance frequencies and couplings |
| `operators.py` | Spin operators and tensor-product embedding |
| `hamiltonian.py` | Static, rotating-frame and RF Hamiltonians |
| `state.py` | Density matrices, state initialization and analysis |
| `pulses.py`, `gates.py` | Physical pulse and gate sequences |
| `evolution.py` | Coherent and dissipative density-matrix evolution |
| `sequence.py` | Pulse and Hamiltonian recording, sequence serialization |
| `spectroscopy.py` | Complex FID, FFT, ppm conversion and nominal transitions |
| `simulator.py` | User-facing experiment API and recorded history |
| `visualization.py`, `workbench.html` | Results, state comparisons and spectroscopic interpretation |

The simulation proceeds from spin-system definition to state initialization,
Hamiltonian construction, RF control and density-matrix evolution, followed by
state inspection, independent readout acquisition and visualization.

## Scope and limitations

- Weakly coupled spin-1/2 systems only; no strong-coupling, dipolar or
  quadrupolar interaction models.
- One RF/detection channel per species, not per spin. Frequency-selective
  composite gates support at most two distinguishable spins per species;
  controlled gates require direct nonzero J-coupling.
- Rectangular pulses, independent-spin relaxation; no explicit B0/B1
  inhomogeneity, correlated relaxation, diffusion or receiver noise.
- Spectroscopic population extraction currently requires one spin per species,
  calibrated excitation, all relevant channels and distinguishable transitions.
  Relaxation, residual coherences and finite pulses can bias the estimate.
  Unsupported readouts still display spectra and computed state information.
- No complete experimental state tomography, mid-circuit projective
  measurements or classical conditional operations. The teleportation example
  uses coherent gate corrections.
- Effective states need not remain positive semidefinite outside the ideal PPS
  regime. Nonphysical effective matrices cannot define measurement probabilities.
- Dense matrix storage grows as 4ⁿ complex entries; histories and temporal
  averaging add further cost. Intended for small spin systems.

## Validation

If the repository includes the physics test suite, run:

```bash
python test.py
```

With the automatic multi-channel API, calling `readout()` without a channel
on a heteronuclear system returns a dictionary instead of raising an error.
Older tests expecting that error need to be updated to check the returned
channel keys.

The revised learning examples were run against the multichannel backend: all
13 completed, generating 22 dashboards and 30 finite, nonzero FID/spectrum
pairs. The stored spectra were checked against independent FFT calculations.
In the tested unitary direct-PPS circuits, the Bell effective overlap was
0.999921 and the coherent teleportation receiver overlap was 0.999383.

Gate fidelities are configuration-dependent, state-specific simulator
comparisons, not process fidelities or experimentally calibrated hardware
performance. The example checks validated generated HTML data, not visual
browser rendering.

## References

- Cavanagh et al., *Protein NMR Spectroscopy: Principles and Practice*, 2nd ed.
- Nielsen and Chuang, *Quantum Computation and Quantum Information*.
