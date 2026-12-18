import numpy as np
import src as nmr

ss = nmr.SpinSystem(
    species=[nmr.NUCLEI_SPECIES.H1, nmr.NUCLEI_SPECIES.C13],
    B0=9.4,
    chemical_shifts=[8.02, 79.19],
    T1=[9.9, 18.5],
    T2=[3.3, 0.3],
    evolution_mode=nmr.EVOLUTION_MODE.LINDBLAD
)

ss.add_coupling(0, 1, 215)

sim = nmr.Simulator(ss, nmr.INITIALIZATION_MODE.PSEUDO_PURE, "00")

# Experiment
# sim.RY(np.pi / 2)
sim.H(0)
sim.CX(0, 1)

# Acquisition
readout = sim.readout(
    spectral_width=500,
    time_domain_points=1024,
    zero_fill=2,
    ppm=True,
    excite=True
)

# Visualization
nmr.visualization.dashboard(
    sim, readout,
    filename="results/main.html",
)