"""Large, homogeneous spatial ensemble; preparation, separate observations and long FIDs."""
from copy import deepcopy
from time import perf_counter
import src as nmr

ss = nmr.SpinSystem(["H1", "C13"], 9.4, [8.02, 79.19], T1=[9.9, 18.5], T2=[3.3, 0.3])
ss.add_coupling(0, 1, 215)
sim = nmr.Simulator(ss, gate_amplitude=50000, spatial_points=1001)

started = perf_counter()
sim.prepare("00")
print(f"PPS error: {nmr.state.pps_error(sim.rho, 0):.3%}")
sim.H(0)
sim.CX(0, 1)
print(f"Preparation and circuit: {perf_counter()-started:.3f} s")

reference = sim.rho.copy()
reconstructed = sim.tomography(1500, 64)
proton, carbon = deepcopy(sim), deepcopy(sim)
proton.observation_block(channel="H1")
carbon.observation_block(channel="C13")
data = {"H1": proton.readout(150, 8192, zero_fill=2, channel="H1", line_broadening=0.1), "C13": carbon.readout(150, 1024, zero_fill=4, channel="C13", line_broadening=0.3)}

print(f"Total runtime: {perf_counter()-started:.3f} s")
nmr.visualization.plot_readout(data, imaginary=False)
nmr.visualization.plot_fid_envelope(data)
nmr.visualization.compare_tomography(reference, reconstructed, epsilon=sim.epsilon)
