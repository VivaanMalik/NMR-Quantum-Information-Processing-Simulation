"""07 — Compare the FID and linewidth with and without relaxation."""
import numpy as np
import src as nmr

for mode in ("unitary", "exponential", "lindblad"):
    ss = nmr.SpinSystem("H1", 9.4, [4.7], T1=2, T2=0.6,
                        evolution_mode=mode)
    sim = nmr.Simulator(ss)
    times, fid, _, _ = sim.readout(100, 1024, 4, excite=True)
    i = np.argmin(abs(times - ss.T2[0]))
    print(mode, "|FID(T2)/FID(0)| =", abs(fid[i] / fid[0]))
    nmr.visualization.dashboard(sim, filename=f"examples/results/t2_{mode}.html")

# With relaxation, the ideal on-resonance FID falls to exp(-1) at T2.
# Unitary evolution does not decay, though a finite acquisition still broadens peaks.
