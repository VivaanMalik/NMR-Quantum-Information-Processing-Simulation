"""Reconstruct a one-spin PPS after physical rotations."""
import src as nmr

ss = nmr.SpinSystem("H1", 9.4, [4.7], T1=2.0, T2=0.4)
# One-spin thermal equilibrium is already a PPS of the most populated basis state.
sim = nmr.Simulator(ss, gate_amplitude=20000, spatial_points=1)
sim.prepare("0")
sim.H(0)
sim.S(0)

reference = sim.rho.copy()
reconstructed = sim.tomography(250, 16)
print(nmr.visualization.tomography_diagnostics(reference, reconstructed))
nmr.visualization.compare_tomography(reference, reconstructed, epsilon=sim.epsilon)
