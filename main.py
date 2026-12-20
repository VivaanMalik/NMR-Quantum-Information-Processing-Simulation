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

sim = nmr.Simulator(
    ss,
    gate_amplitude=50000,
    history={nmr.HISTORY.PULSE: True, nmr.HISTORY.GATE:True}
)

sim.H(0)

print(sim.history[nmr.HISTORY.GATE])