"""11 — Prepare a Bell state and compare computed and NMR-estimated populations."""
import numpy as np
import src as nmr

ss = nmr.SpinSystem(["H1", "C13"], 9.4, [8.02, 79.19], 9.9, 3.3,
                    evolution_mode="unitary")
ss.add_coupling(0, 1, 215)
sim = nmr.Simulator(ss, initialization="pps", bitstring="00")
sim.H(0)
sim.CX(0, 1)

ideal = np.array([1, 0, 0, 1]) / np.sqrt(2)
print("Effective Bell overlap:", np.vdot(ideal, sim.rho_eff @ ideal).real)
print("Computed probabilities:", sim.probabilities())

sim.readout(500, 1024, 2, excite=True)
nmr.visualization.dashboard(sim, filename="examples/results/bell_state.html")

# The spectra estimate populations, not the off-diagonal Bell coherence.
# Inspect the effective density matrix to see that coherence in simulation.
