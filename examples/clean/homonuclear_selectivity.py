"""Three protons: hard versus frequency-selective RF."""
import numpy as np
import src as nmr

ss = nmr.SpinSystem("H1", 9.4, [1.0, 1.5, 2.0], T1=9.9, T2=3.3)
# No couplings here; isolate RF spillover.
for amplitude in (50000, 50):
    sim = nmr.Simulator(ss, gate_amplitude=amplitude, spatial_points=1)
    initial = np.array([sim.bloch_vector(i, effective=False).ravel()[2] for i in range(ss.n)])

    sim.X(0)

    final = np.array([sim.bloch_vector(i, effective=False).ravel()[2] for i in range(ss.n)])
    print(f"RF: {amplitude} Hz; duration: {sim.time*1000:.3f} ms")
    print("Normalized longitudinal magnetization:", final/initial)
    nmr.visualization.plot_bloch(sim, effective=False)
