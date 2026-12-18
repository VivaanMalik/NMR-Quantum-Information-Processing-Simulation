"""06 — Observe T1 relaxation using an inversion and recovery delay."""
import src as nmr

ss = nmr.SpinSystem("H1", 9.4, [4.7], T1=2, T2=0.6,
                    evolution_mode="exponential")
sim = nmr.Simulator(ss)

# Repeat independent experiments; reset before each inversion.
for delay in (0, 2, 6):
    sim.reset()
    sim.X(0)
    sim.delay(delay)
    _, fid, _, _ = sim.readout(100, 1024, 2, excite=True)
    # Preserve the sign, which changes as longitudinal magnetization recovers.
    print(f"Delay {delay} s: signed FID(0) = {fid[0].real:.6g}")
    nmr.visualization.dashboard(sim, filename=f"examples/results/inversion_recovery_{delay}s.html")
