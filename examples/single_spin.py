"""Single-proton thermal NMR: excite and detect transverse magnetization."""
import numpy as np
import src as nmr

ss = nmr.SpinSystem("H1", 9.4, [4.7], T1=2.0, T2=0.12)
sim = nmr.Simulator(ss, gate_amplitude=20000, spatial_points=1)
# Uniform one-region sample; no spatial-gradient experiment in this example.
sim.rotation_pulse(0, np.pi/2, 20000, phase=np.pi/2)

data = sim.readout(500, 256, zero_fill=4, ppm=True)
nmr.visualization.dashboard(
    sim, readout=data, acquisition_rho=sim.rho,
    spectral_width=500, ppm=True, filename="single_spin.html"
)
