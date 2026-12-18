"""04 — Select one spin in a homonuclear system using a targeted gate."""
import numpy as np
import src as nmr

ss = nmr.SpinSystem("H1", 9.4, [6.2, 8.2], 2, 0.6,
                    evolution_mode="exponential")
sim = nmr.Simulator(ss)

# Change target to 1 and rerun to excite the other chemical shift.
sim.RY(np.pi / 2, target=0)

# The circuit already created transverse magnetization. Do not excite again.
sim.readout(1000, 2048, 2, ppm=True)
nmr.visualization.dashboard(sim, filename="examples/results/selective_excitation.html")
