"""Three protons: compare hard RF with weak, frequency-selective RF."""
import numpy as np
import src as nmr

ss = nmr.SpinSystem("H1", 9.4, [1.0, 1.5, 2.0], T1=9.9, T2=3.3)
# No J-couplings here: isolate RF spillover from the effects of coupling.
for amplitude in (50000, 50):
    sim = nmr.Simulator(ss, gate_amplitude=amplitude, spatial_points=1)
    initial = [sim.expectation(nmr.operators.embed(nmr.operators.Z, i, ss.n),
                              effective=False).real for i in range(ss.n)]
    sim.X(0)
    final = [sim.expectation(nmr.operators.embed(nmr.operators.Z, i, ss.n),
                            effective=False).real for i in range(ss.n)]
    print(f"{amplitude:5g} Hz RF; {1e3*sim.time:.3f} ms")
    print("Normalized longitudinal magnetization:", np.asarray(final)/initial)
    # -1 means inversion, +1 means nearly unchanged; this is not a fidelity.
