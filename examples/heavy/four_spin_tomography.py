"""Full 4-spin, 255-coefficient calibrated reconstruction with finite RF pulses."""
from time import perf_counter
import numpy as np
import src as nmr

ss = nmr.SpinSystem(["H1", "C13", "N15", "P31"], 9.4, [8.02, 79.19, 114.0, 4.5], T1=[9.9, 18.5, 6.0, 4.0], T2=[3.3, 0.3, 0.6, 0.4])
ss.add_coupling(0, 1, 215)
ss.add_coupling(1, 2, 22)
ss.add_coupling(2, 3, 15)
ss.add_coupling(0, 3, 7)

sim = nmr.Simulator(ss, gate_amplitude=50000, spatial_points=1)
sim.H(0)
sim.CX(0, 1)
sim.CX(1, 2)
sim.RY(np.pi/3, 3)

reference = sim.rho.copy()
t = perf_counter()
reconstructed = sim.tomography(3000, 16)
error = np.linalg.norm(reconstructed-reference)/np.linalg.norm(reference-np.eye(ss.dim)/ss.dim)

print(f"Settings: {3**ss.n}; coefficients: {4**ss.n-1}")
print(f"Tomography: {perf_counter()-t:.3f} s; deviation-relative error: {error:.3e}")
nmr.visualization.plotmatrix(reconstructed)
