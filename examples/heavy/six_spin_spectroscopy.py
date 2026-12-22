"""Weakly coupled 6-spin homonuclear spectrum; no claim of ideal selectivity."""
from time import perf_counter
import numpy as np
import src as nmr

ss = nmr.SpinSystem("H1", 9.4, [1.1, 2.35, 3.7, 5.1, 6.4, 7.8], T1=3.0, T2=[0.08, 0.12, 0.15, 0.10, 0.09, 0.13], lindblad_solver=nmr.LINDBLAD_SOLVER.AUTO)
for i, J in enumerate([8.0, 11.0, 7.5, 12.0, 6.0]):
    ss.add_coupling(i, i+1, J)

sim = nmr.Simulator(ss, gate_amplitude=6000, spatial_points=9, field_inhomogeneity=2e-8, rf_inhomogeneity=0.06, receiver_noise=1e-9, seed=17)
started = perf_counter()
sim.rotation_pulse(2, np.pi/2, 6000, phase=np.pi/2, carrier_offset=-ss.offset(2)/(2*np.pi))
sim.delay(0.001)
data = sim.readout(4000, 4096, zero_fill=2, channel="H1", line_broadening=0.8)

print(f"Six-spin Hilbert dimension: {ss.dim}; Liouville dimension: {ss.dim**2}")
print(f"Runtime: {perf_counter()-started:.3f} s")
nmr.visualization.plot_readout(data, imaginary=False)
nmr.visualization.plot_fid_envelope(data)
