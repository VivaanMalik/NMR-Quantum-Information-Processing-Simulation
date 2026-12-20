"""Two-spin variational Ising experiment with physical NMR preparation and readout.

Run from the project root:
    python main.py

The workbench displays the simulated pre-observation state and its separately
acquired tomographic reconstruction, as well as the full physical timeline.
"""

from pathlib import Path
from time import perf_counter

import numpy as np
import src as nmr


started = perf_counter()

# Weakly coupled heteronuclear sample.
ss = nmr.SpinSystem(
    species=[nmr.NUCLEI_SPECIES.H1, nmr.NUCLEI_SPECIES.C13],
    B0=9.4,
    chemical_shifts=[8.02, 79.19],
    T1=[9.9, 18.5],
    T2=[3.3, 0.3],
    temperature=300,
    evolution_mode=nmr.EVOLUTION_MODE.LINDBLAD
)
ss.add_coupling(0, 1, 215.0)

# Small, illustrative transmitter calibration errors.
ss.rf_amplitude_error[nmr.NUCLEI_SPECIES.H1] = 0.0025
ss.rf_amplitude_error[nmr.NUCLEI_SPECIES.C13] = -0.003
ss.rf_phase_error[nmr.NUCLEI_SPECIES.H1] = np.deg2rad(0.4)
ss.rf_phase_error[nmr.NUCLEI_SPECIES.C13] = np.deg2rad(-0.3)

sim = nmr.Simulator(
    ss,
    gate_amplitude=[50000, 45000],
    sample_length=0.01,
    spatial_points=401,
    gradient_strength=0.3,
    gradient_duration=0.002,
    field_inhomogeneity=0.0,
    rf_inhomogeneity=0.0,
    receiver_noise=1e-8,
    seed=42,
    history={
        nmr.HISTORY.GATE: True,
        nmr.HISTORY.PULSE: True,
        nmr.HISTORY.STATE: True,
        nmr.HISTORY.HAMILTONIAN: True
    }
)

# Physical PPS. The simulator starts from thermal equilibrium.
print("Preparing |00> pseudo-pure state...", flush=True)
sim.prepare("00")
print(f"  Polarization: {sim.epsilon:.6e}")
print(f"  Preparation error: {100*nmr.state.pps_error(sim.rho, 0):.3f}%")
print(f"  Preparation time: {sim.time*1000:.3f} ms")

# Two-layer QAOA-inspired variational circuit.
#
# Dimensionless Ising objective:
#     C = Z0 Z1 + h0 Z0 + h1 Z1
# Cost evolution is synthesized as CX-RZ-CX and local RZ rotations.
# These coefficients are optimization weights, NOT physical J couplings.
h0, h1 = 0.65, -0.42
angles = [(0.68, 0.38), (0.41, 0.24)]

print("\nExecuting variational circuit...", flush=True)

sim.H(0)
sim.H(1)

for layer, (gamma, beta) in enumerate(angles):
    # Cost layer: exp[-i gamma (Z0 Z1 + h0 Z0 + h1 Z1)].
    sim.RZ(2 * gamma * h0, 0)
    sim.RZ(2 * gamma * h1, 1)
    sim.CX(0, 1)
    sim.RZ(2 * gamma, 1)
    sim.CX(0, 1)

    # Mixer layer: exp[-i beta (X0 + X1)].
    sim.RX(2 * beta, 0)
    sim.RX(2 * beta, 1)

    # Deliberate inter-layer free evolution; not an ideal QAOA circuit.
    if layer < len(angles) - 1:
        sim.delay(0.00035)

# A controlled, off-resonant RF perturbation to make carrier-offset,
# pulse-phase and Hamiltonian inspection interesting.
sim.apply_pulse(
    target=0,
    amplitude=2500,
    duration=12e-6,
    phase=np.pi / 5,
    carrier_offset=180
)
sim.delay(0.0005)

# Save the simulated circuit/perturbation state BEFORE observation.
rho_reference = sim.rho.copy()
reference_time = sim.time
rho_eff = sim.rho_eff.copy()

print(f"  Pre-observation time: {reference_time*1000:.3f} ms")
print("  Effective basis diagonal (not clipped):")
for index, value in enumerate(np.diag(rho_eff).real):
    print(f"    |{index:02b}> : {value:+.6f}")

# Tomography is a separate simulated acquisition, not a direct copy of rho.
# Its calibration is expensive, so use modest time-domain sampling.
print("\nAcquiring tomography...", flush=True)
rho_tomo = sim.tomography(
    spectral_width=1500,
    time_domain_points=32
)

identity = np.eye(ss.dim) / ss.dim
relative_error = (
    np.linalg.norm(rho_tomo - rho_reference)
    / np.linalg.norm(rho_reference - identity)
)
print(f"  Deviation-relative reconstruction error: {100*relative_error:.3f}%")

# Explicit observation: gradient followed by species-channel excitation.
# Retain its boundaries so that the physical timeline can show the block.
print("\nApplying observation block...", flush=True)
observation_start = sim.time
sim.observation_block()
observation_end = sim.time
rho_acquisition = sim.rho.copy()

# Two spectrometer channels, using the simulator's own acquisition API.
# With the current uncached exact Lindblad integrator this step can take time.
print("Acquiring H1 and C13 spectra...", flush=True)
readout = sim.readout(
    spectral_width=1200,
    time_domain_points=128,
    zero_fill=8,
    phase=0,
    carrier_offset=0,
    ppm=False
)

# Export the standalone workbench. No extra files beyond the generated HTML
# are required. All four optional histories feed their respective views.
output = Path("nmr_workbench.html")
path = nmr.visualization.dashboard(
    sim,
    readout=readout,
    rho=rho_reference,
    tomography_result=rho_tomo,
    acquisition_rho=rho_acquisition,
    reference_time=reference_time,
    observation_start=observation_start,
    observation_end=observation_end,
    spectral_width=1200,
    ppm=False,
    phase=0,
    carrier_offset=0,
    filename=output,
    theme="dark",
    open_browser=True
)

print("\nRecorded histories:")
for name, records in sim.history.items():
    print(f"  {name:<12} : {len(records) if records is not None else 'disabled'}")

print(f"Physical experiment time: {sim.time*1000:.3f} ms (through observation)")
print(f"Total computation time: {perf_counter()-started:.2f} s")
print(f"Workbench: {path}")
