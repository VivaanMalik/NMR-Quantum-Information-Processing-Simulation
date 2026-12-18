import numpy as np
import src as nmr

ss = nmr.SpinSystem(
    species="H1",
    B0=9.4,
    chemical_shifts=[6.2, 7.1],
    T1=2.0,
    T2=1.0,
    evolution_mode="exponential"
)

ss.add_coupling(0, 1, 7.0)

sim = nmr.Simulator(ss)

# Experiment
sim.RY(np.pi / 2)

# Acquisition
readout = sim.readout(
    spectral_width=500,
    time_domain_points=4096,
    zero_fill=2,
    ppm=True
)

# Visualization
nmr.visualization.dashboard(
    sim, readout,
    filename="results/main.html"
)