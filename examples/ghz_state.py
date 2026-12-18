"""12 (optional) — Extend the Bell circuit to a three-spin GHZ state."""
import numpy as np
import src as nmr

# Illustrative fully coupled three-species system.
ss = nmr.SpinSystem(["H1", "C13", "F19"], 9.4, [6.2, 120, -100], 2, 0.6,
                    evolution_mode="unitary")
ss.add_coupling(0, 1, 150)
ss.add_coupling(0, 2, 130)
ss.add_coupling(1, 2, 120)
sim = nmr.Simulator(ss, initialization="pps", bitstring="000")

sim.H(2)
sim.CX(2, 0)
sim.CX(2, 1)
print("Computed probabilities [000 ... 111]:", np.round(sim.probabilities(), 5))

# All three species are acquired independently; inspect the output matrix too.
sim.readout(500, 2048, 2, excite=True)
nmr.visualization.dashboard(sim, filename="examples/results/ghz_state.html")
