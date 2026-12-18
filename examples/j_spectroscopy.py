"""02 — Observe chemical shifts and scalar-coupling splitting in one species."""
import src as nmr

ss = nmr.SpinSystem("H1", 9.4, [6.2, 7.1], T1=2, T2=1,
                    evolution_mode="exponential")
ss.add_coupling(0, 1, 7)  # Hz
sim = nmr.Simulator(ss)

# Both protons share the H1 receiver; two doublets should be visible.
sim.readout(500, 4096, 2, ppm=True, excite=True)
print("Receiver channels:", ss.channels)
print("Expected within-doublet splitting:", ss.get_coupling(0, 1), "Hz")

nmr.visualization.dashboard(sim, filename="examples/results/j_spectroscopy.html")
