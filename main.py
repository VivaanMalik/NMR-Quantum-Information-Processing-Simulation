import src as nmr
import numpy as np

ss = nmr.SpinSystem("H1", 9.4, [6.2, 7.1], [2, 2], [0.6, 0.8])
ss.add_coupling(0, 1, 7)

sim = nmr.Simulator(ss)

sim.prepare("00")
sim.H(0)
sim.CX(0, 1)

rho = sim.rho.copy()

sim.RY(np.pi/2)

carrier_offset = (ss.offset(0) + ss.offset(1))/(4*np.pi)

readout = sim.readout(
    spectral_width=1000,
    time_domain_points=16384,
    zero_fill=2,
    carrier_offset=carrier_offset
)

nmr.visualization.dashboard(
    sim, readout,
    rho=rho,
    carrier_offset=carrier_offset
)