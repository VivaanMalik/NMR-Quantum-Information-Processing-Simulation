# Short tutorial

[README](README.md) · [API and physics reference](DOCUMENTATION.md)

Run from the repository root.

## 1. Excite and detect

`python -m examples.single_spin`

Thermal equilibrium is almost maximally mixed, with a small population
difference. An RF rotation about y converts longitudinal magnetization to the
transverse plane. Readout returns the complex FID and FFT; it neither applies
RF nor advances the simulator. In the example, the sample has one uniform
spatial region. Change T2 to see FID decay and linewidth change.

## 2. Quantum circuit on physical PPS

`python -m examples.bell_state`

The simulator starts in equilibrium. `sim.prepare("00")` uses actual
transition-selective pulses and gradients, then `sim.H(0); sim.CX(0,1)` uses
finite-duration pulses and J evolution. The effective state removes the
identity background using the prepared polarization; it is not the physical
density matrix. Tomography independently reconstructs the state before
observation. `observation_block()` then modifies the system with gradient and
excitation; `readout()` measures the resulting transverse coherences.

The example uses the optional split model for speed. Change to exact
Lindblad and compare. PPS preparation is conditional; if it fails, inspect
transition resolution, relaxation and spatial convergence instead of replacing
the state with an ideal matrix.

## 3. Why a channel is not a qubit

`python -m examples.homonuclear_selectivity`

Three protons have distinct chemical shifts but share one RF channel.
A 50 kHz nominal X pulse is far broader than their separation; compare the
three normalized longitudinal magnetizations with a 50 Hz pulse. Weak
irradiation favors frequency selection in this uncoupled example, but takes
longer and therefore accumulates relaxation, J evolution and pulse errors.

## 4. Inspect the workbench

The first two examples generate standalone HTML files. Enable individual
history keys before running if you want the corresponding tabs; disabled
histories are not reconstructed afterwards. Save a pre-observation reference
and the acquired tomography result explicitly. View physical and effective
matrices separately and use the pulse timeline to examine actual applied
frequencies, amplitudes, phases, delays and gradients.

## 5. Validate your changes

`python test.py --quick` for a fast regression and `python test.py` for the
full bounded suite. Read the JSON result. A LIMIT is not automatically a bug:
for example, crosstalk is physically expected when the RF amplitude greatly
exceeds the resonance separation. Exact GAMMA comparison uses the supplied
archived fixture in the same directory.
