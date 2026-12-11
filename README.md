# NMR Quantum Information Processing Simulation

A physics-based simulator for Nuclear Magnetic Resonance (NMR)
Quantum Information Processing, developed using NumPy, SciPy
and Matplotlib.

The simulator implements quantum logic gates through physical
RF pulses and scalar coupling interactions rather than ideal
quantum gate matrices, incorporating relaxation and realistic
spin dynamics.

## Features

- Configurable weakly coupled nuclear spin systems
- Thermal equilibrium and pseudo-pure state preparation
- Laboratory and rotating-frame Hamiltonians
- RF pulse-based quantum logic gates
- Lindblad evolution with T1 and T2 relaxation
- FID acquisition and NMR spectroscopy
- Density matrix and Bloch sphere visualizations

## Architecture

[![Architecture diagram of vivaanmalik/nmr-quantum-information-processing-simulation](https://gitdiagram.com/vivaanmalik/nmr-quantum-information-processing-simulation/diagram.png)](https://gitdiagram.com/vivaanmalik/nmr-quantum-information-processing-simulation?utm_source=readme&utm_medium=picture)

## Simulation Workflow

1. **System Initialization (`system.py`)**
   - Define nuclear species, magnetic field, chemical shifts,
     relaxation times, temperature and scalar couplings.
   - Calculate resonance frequencies and centre the RF transmitter.

2. **Operator Construction (`operators.py`)**
   - Define fundamental spin operators and Pauli matrices.
   - Construct multi-spin operators using tensor products.

3. **Hamiltonian Construction (`hamiltonian.py`)**
   - Construct Zeeman, chemical shift, scalar coupling and
     RF interaction Hamiltonians.
   - Obtain the laboratory and rotating-frame Hamiltonians.

4. **State Preparation (`state.py`)**
   - Calculate the thermal equilibrium density matrix using
     the Boltzmann distribution.
   - Prepare approximate pseudo-pure states through temporal averaging.

5. **Quantum Control (`gates.py`, `pulses.py`)**
   - Decompose quantum logic gates into RF pulses and free evolution.
   - Implement selective rotations using chemical shift evolution
     and two-qubit gates using scalar coupling interactions.

6. **Density Matrix Evolution (`evolution.py`)**
   - Construct relaxation operators using T1 and T2.
   - Numerically integrate the Lindblad master equation during
     RF pulses and free evolution.

7. **State Analysis (`state.py`)**
   - Calculate expectation values, purity, reduced density matrices
     and individual spin Bloch vectors.

8. **Signal Acquisition (`spectroscopy.py`)**
   - Simulate Free Induction Decay (FID) by detecting transverse
     magnetization during free evolution.
   - Convert the time-domain signal into a frequency-domain
     NMR spectrum using FFT and zero-filling.

9. **Visualization (`visualization.py`)**
   - Display physical and effective computational density matrices.
   - Visualize Bloch vectors, gate evolution, FID and NMR spectra.

The entire workflow is coordinated through the `Simulator` class
in `simulator.py`, providing a unified interface for state
preparation, quantum control, state analysis and signal acquisition.

## Current Scope

- Homonuclear spin-1/2 systems under the weak-coupling approximation.
- Generalized Hamiltonian construction and density matrix evolution.
- Two-qubit quantum gate and pseudo-pure state preparation protocols.
- Independent-spin relaxation using the Lindblad master equation.
- Rectangular RF pulses and idealized signal detection.

## Dependencies

- NumPy
- SciPy
- Matplotlib

## References

- Cavanagh et al., *Protein NMR Spectroscopy: Principles
  and Practice*, 2nd Edition.
- Nielsen and Chuang, *Quantum Computation and Quantum
  Information*.