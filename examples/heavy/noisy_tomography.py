"""A 101-region B0/B1-varying sample with calibrated noisy tomography."""
from time import perf_counter
import numpy as np
import src as nmr

ss = nmr.SpinSystem(["H1", "C13"], 9.4, [8.02, 79.19], T1=[9.9, 18.5], T2=[3.3, 0.3])
ss.add_coupling(0, 1, 215)
ss.rf_amplitude_error["H1"] = 0.01
ss.rf_phase_error["C13"] = np.deg2rad(1.0)

sim = nmr.Simulator(ss, gate_amplitude=50000, spatial_points=101, field_inhomogeneity=2e-8, rf_inhomogeneity=0.04, receiver_noise=1e-9, seed=18)
sim.H(0)
sim.CX(0, 1)
sim.rotation_pulse(1, np.pi/3, 30000, phase=0.24)
sim.delay(0.001)

reference = sim.rho.copy()
t = perf_counter()
reconstructed = sim.tomography(3000, 64)
error = np.linalg.norm(reconstructed-reference)/np.linalg.norm(reference-np.eye(ss.dim)/ss.dim)
print(f"Tomography runtime: {perf_counter()-t:.3f} s")
print(f"Relative deviation-state reconstruction error: {error:.3%}")
nmr.visualization.compare_tomography(reference, reconstructed)
sim.rotation_pulse(0, np.pi/2, 50000, phase=np.pi/2)
data = sim.readout(500, 4096, channel="H1", line_broadening=0.5)
nmr.visualization.plot_readout(data, imaginary=False, pre_broadening=True, post_broadening=True)
