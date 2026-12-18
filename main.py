import numpy as np
import src as nmr

# Two-spin homonuclear proton system
ss = nmr.SpinSystem(
    species="H1",
    B0=9.4,
    chemical_shifts=[6.2, 7.1],
    T1=2,
    T2=0.6,
    evolution_mode="lindblad"
)

ss.add_coupling(0, 1, 7)

sim = nmr.Simulator(ss)

# Physical pseudo-pure state preparation
sim.prepare("00")

# Bell state circuit
sim.H(0)
sim.CX(0, 1)

# NMR acquisition
readout = sim.readout(
    spectral_width=1000,
    time_domain_points=8192,
    zero_fill=2,
    ppm=True
)

# Full visualization with comparative benchmarking
nmr.visualization.dashboard(
    sim,
    readout,
    benchmark=True
)