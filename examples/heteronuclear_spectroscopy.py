"""03 — Acquire H1 and C13 independently, using a single readout call."""
import src as nmr

# Illustrative H-C pair, not a fitted experimental sample.
ss = nmr.SpinSystem(["H1", "C13"], 9.4, [8.02, 79.19],
                    T1=[9.9, 18.5], T2=[3.3, 0.3],
                    evolution_mode="exponential")
ss.add_coupling(0, 1, 215)
sim = nmr.Simulator(ss)

# Omit channel: acquire a 90-degree readout on each species separately.
readouts = sim.readout(500, 2048, 2, ppm=True, excite=True)
for channel, (times, fid, frequencies, spectrum) in readouts.items():
    print(channel, "initial FID =", fid[0])

# Both spectra are included; each channel has its own frequency reference.
nmr.visualization.dashboard(sim, filename="examples/results/heteronuclear_spectroscopy.html")
