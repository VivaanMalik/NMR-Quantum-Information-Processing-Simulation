# NMR Quantum Information Processing Simulation

A physics-based Python simulator for liquid-state Nuclear Magnetic Resonance
(NMR) and Quantum Information Processing (QIP). It models quantum logic gates
as finite-duration radio-frequency (RF) pulses and scalar-coupling evolution,
rather than applying ideal quantum gate matrices directly to the state.

The simulator is code-driven: define a spin system, prepare its density matrix,
apply pulses or quantum gates, acquire a Free Induction Decay (FID), and inspect
the results through an offline interactive workbench.

## Features

- **Spin systems:** configurable homonuclear and heteronuclear spin-1/2 nuclei,
  chemical shifts, static magnetic field, temperature, scalar couplings, and
  spin-dependent relaxation times.
- **Initialization:** thermal equilibrium, pure states, direct pseudo-pure
  states (PPS), physical temporal-averaging PPS preparation, and custom density
  matrices.
- **Quantum control:** RF pulse amplitude, duration, phase and carrier offset;
  selective and nonselective rotations, free evolution, refocusing, and
  physically implemented X, Y, Z, H, S, T, RX, RY, RZ, CX and CZ gates.
- **Spin dynamics:** laboratory and rotating-frame Hamiltonians, with three
  evolution modes: unitary (no relaxation), exponential relaxation via local
  dissipative channels and Strang splitting, and Lindblad master-equation
  integration.
- **NMR spectroscopy:** complex FID acquisition, Fourier transformation,
  zero-filling, receiver phase correction, frequency/ppm axes, and separate
  acquisition channels for each nuclear species.
- **State analysis and visualization:** physical, effective and deviation
  density matrices; Bloch vectors, probabilities, purity and partial traces;
  logical circuits, physical pulse timelines, recorded Hamiltonians,
  state-specific fidelity comparisons, synthetic measurement shots, and
  downloadable plots in a local browser dashboard.
- **History and reproducibility:** operation, pulse, Hamiltonian and acquisition
  records, and pulse-sequence export and replay.

## Architecture

[![Architecture diagram](https://gitdiagram.com/diagram-badge.svg)](https://gitdiagram.com/vivaanmalik/nmr-quantum-information-processing-simulation?utm_source=readme&utm_medium=badge)

| Module | Responsibility |
| --- | --- |
| `system.py` | Spin-system parameters, nuclear species, resonance offsets, channels and couplings |
| `operators.py` | Spin and Pauli operators, tensor products and operator embedding |
| `hamiltonian.py` | Laboratory, rotating-frame, scalar-coupling and RF Hamiltonians |
| `state.py` | Initialization, temporal averaging and density-matrix analysis |
| `pulses.py` | Finite-duration rectangular RF pulses and free-evolution delays |
| `gates.py` | Physical single- and two-qubit gate sequences and refocusing |
| `evolution.py` | Unitary propagators, exponential and Lindblad relaxation |
| `sequence.py` | Recording, exporting and loading physical pulse sequences |
| `spectroscopy.py` | Detection operators, FID acquisition, FFT and ppm conversion |
| `simulator.py` | Unified public interface and experiment history |
| `visualization.py`, `workbench.html` | Export and display the offline results dashboard |

### Simulation workflow

1. Define the spin system and calculate its resonance frequencies and
   species-specific rotating reference frames.
2. Construct the multi-spin operators and Hamiltonians.
3. Initialize the physical density matrix.
4. Apply RF pulses, delays or quantum gates, updating the density matrix using
   the chosen evolution mode.
5. Calculate state observables and optionally apply a spectroscopic readout pulse
   or coherence-decoding sequence.
6. Acquire the physical FID and transform it into an NMR spectrum.
7. Inspect the state, pulse sequence, Hamiltonians, circuit and spectrum in the
   workbench.

The `Simulator` class coordinates these steps. The `show` helpers in the examples
do not implement simulation physics.

## Installation

Clone the repository and run the following commands from its root:

```bash
git clone https://github.com/VivaanMalik/NMR-Quantum-Information-Processing-Simulation.git
cd NMR-Quantum-Information-Processing-Simulation
python -m pip install -r requirements.txt
```

The current simulator and workbench require Python, NumPy, SciPy and a modern
web browser. The offline dashboard does not require a server, Streamlit, or a
separate JavaScript installation. Matplotlib is not required by the current
example dashboard workflow.

## Getting started

`main.py` is an editable starting point rather than a fixed quantum circuit.
Its default experiment excites two coupled protons at thermal equilibrium and
produces their J-split NMR spectrum.

```bash
python main.py
```

```python
import numpy as np
import src as nmr

ss = nmr.SpinSystem(
    species="H1",
    B0=9.4,
    chemical_shifts=[6.2, 7.1],
    T1=2.0,
    T2=1.0,
    evolution_mode="exponential",
)
ss.add_coupling(0, 1, 7.0)

sim = nmr.Simulator(ss, initialization="thermal")
sim.RY(np.pi / 2)

readout = sim.readout(
    spectral_width=500,
    time_domain_points=4096,
    zero_fill=2,
    ppm=True,
)
nmr.visualization.dashboard(sim, readout, filename="results/main.html")
```

Modify the system definition and the pulse/gate sequence in `main.py` to run
your own experiment. Magnetic field is in tesla, shifts in ppm, relaxation
times and pulse durations in seconds, RF amplitude, carrier offset and
J-couplings in Hz, and rotation angles and phases in radians. Here
`spectral_width` is the **half-width** in Hz; the acquisition dwell time is
`1 / (2 * spectral_width)`.

The dashboard is saved as a standalone HTML file and opens in the default
browser. Use `open_browser=False` to save it without opening it. The acquisition
itself does not overwrite the simulated density matrix.

### Multiple nuclear species

For mixed species, supply a species name for acquisition, and pass a dictionary
of acquisitions to the dashboard:

```python
readout = {
    channel: sim.readout(500, 2048, 2, ppm=True, channel=channel)
    for channel in ss.channels
}
nmr.visualization.dashboard(sim, readout, filename="results/multichannel.html")
```

## Examples

The `examples/` directory contains 13 runnable experiments. Each includes
physical NMR signal acquisition, an FFT spectrum and an interactive dashboard.
Run them as Python modules from the repository root (not from inside
`examples/`).

| Experiment | Module | Demonstration |
| --- | --- | --- |
| Thermal equilibrium | [`thermal_equilibrium`](examples/thermal_equilibrium.py) | Equilibrium populations and 90° excitation |
| Pseudo-pure states | [`pseudo_pure`](examples/pseudo_pure.py) | Thermal vs temporal-averaged PPS spectra |
| Selective excitation | [`selective_excitation`](examples/selective_excitation.py) | Target individual resolved proton resonances |
| Off-resonance excitation | [`off_resonance_excitation`](examples/off_resonance_excitation.py) | Carrier-offset effects on finite RF pulses |
| Inversion recovery | [`inversion_recovery`](examples/inversion_recovery.py) | Signed FID intensity vs recovery delay (T1) |
| Transverse relaxation | [`t2_relaxation`](examples/t2_relaxation.py) | FID decay and homogeneous linewidth (T2) |
| Spin echo | [`spin_echo`](examples/spin_echo.py) | Refocusing of chemical-shift evolution |
| J-coupling spectroscopy | [`j_spectroscopy`](examples/j_spectroscopy.py) | Resolved scalar-coupling doublets |
| Heteronuclear spectroscopy | [`heteronuclear_spectroscopy`](examples/heteronuclear_spectroscopy.py) | Separate H1 and C13 spectra |
| Quantum logic gates | [`quantum_gates`](examples/quantum_gates.py) | Single-qubit gates, CX and CZ with spectroscopic detection |
| Bell state | [`bell_state`](examples/bell_state.py) | Physical PPS Bell preparation and coherence decoding |
| GHZ state | [`ghz_state`](examples/ghz_state.py) | Three-qubit preparation and coherence decoding |
| Quantum teleportation | [`coherent_teleportation`](examples/coherent_teleportation.py) | Coherent controlled corrections and receiver readout |

For example:

```bash
python -m examples.bell_state
python -m examples.heteronuclear_spectroscopy
python -m examples.inversion_recovery
```

Generated dashboards default to `examples/results/`. Relaxation sweeps also
export CSV and SVG plots. To generate results without opening browser tabs
(Linux/macOS):

```bash
NMR_NO_BROWSER=1 python -m examples.ghz_state
```

Set `NMR_EXAMPLE_OUTPUT` to redirect experiment output.

## Scope and limitations

This is a small-system, liquid-state NMR simulator, not a calibrated digital twin
of a particular spectrometer.

- **Spin model:** spin-1/2 nuclei only (H1, C13, N15, F19, P31 and Cd113); uses the
  weak-coupling secular scalar interaction. Strong coupling, quadrupolar nuclei
  and general dipolar interactions are not modeled. Users must choose
  physically valid weak-coupling parameters.
- **Control:** rectangular RF pulses and one channel per nuclear species.
  Individual frequency-selective gates currently support at most two spins per
  species; two spins with identical resonance offsets cannot be selectively
  addressed by the implemented composite sequence. Controlled gates require
  nonzero direct coupling. Finite pulse duration and residual couplings can
  introduce gate errors.
- **Relaxation:** independent-spin T1/T2 relaxation with no explicit B0/B1
  inhomogeneity, diffusion, correlated relaxation or instrument noise.
  The unitary mode omits relaxation entirely. The exponential mode approximates
  simultaneous driven evolution and relaxation through splitting.
- **Detection:** idealized ensemble transverse-magnetization detection.
  Synthetic computational-basis shots are illustrative, not physical NMR
  transients. Bell/GHZ spectra require coherence-to-magnetization conversion
  and are not standalone entanglement witnesses.
- **Initialization and interpretation:** the effective PPS density matrix is a
  computational representation, not the physical thermal ensemble. Pure-state
  initialization is a theoretical diagnostic. An effective matrix can become
  nonphysical under some conditions and must not be interpreted as probabilities
  or physical-state fidelity in those cases.
- **Algorithms:** the teleportation example uses coherent corrections, not
  mid-circuit projective measurements or classical feed-forward.
- **Scalability:** dense density matrices have dimension
  2^n × 2^n (4^n complex entries). Their storage, evolution, and recorded history
  become expensive as the number of spins increases.

## Validation

Run the repository's physics checks:

```bash
python test.py
```

The current suite passed **16/16** test groups, and all **13/13** revised examples
passed their numerical checks. The examples produced 25 full, finite, nonzero
FID/spectrum pairs whose stored FFTs were independently verified.

| Representative diagnostic | Result |
| --- | ---: |
| Single-qubit example state fidelity | 99.998% |
| CX example state fidelity | 99.629% |
| CZ example state fidelity | 99.386% |
| Bell effective PPS overlap | 98.849% |
| GHZ example state fidelity | 97.960% |
| Coherent teleportation receiver fidelity | 98.169% |
| H1 and C13 J splitting (expected 150 Hz) | 149.902 Hz |
| T2 linewidth (expected 0.5305 Hz) | 0.5328 Hz |

These results refer to the supplied configurations; they are not universal
gate/process fidelity guarantees or comparisons to experimental hardware.
Interactive browser rendering was not retested during the example validation.

## References

- Cavanagh et al., *Protein NMR Spectroscopy: Principles and Practice*,
  2nd Edition.
- Nielsen and Chuang, *Quantum Computation and Quantum Information*.
