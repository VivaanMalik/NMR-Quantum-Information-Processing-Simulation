"""Excite a thermal proton and inspect its FID and spectrum."""
import numpy as np
import src as nmr

ss = nmr.SpinSystem("H1", 9.4, [4.7], T1=2.0, T2=0.12)
sim = nmr.Simulator(ss, gate_amplitude=20000, spatial_points=1)

sim.rotation_pulse(0, np.pi/2, 20000, phase=np.pi/2)
data = sim.readout(250, 512, zero_fill=4, ppm=True)

print(nmr.visualization.acquisition_info(data, ppm=True))
nmr.visualization.plot_readout(data, channel="H1", ppm=True)
