"""Compare actual dense, sparse, matrix-free and automatic 5-spin dynamics."""
from time import perf_counter
import numpy as np
import src as nmr

reference = None
for solver in (nmr.LINDBLAD_SOLVER.DENSE, nmr.LINDBLAD_SOLVER.SPARSE, nmr.LINDBLAD_SOLVER.MATRIX_FREE, nmr.LINDBLAD_SOLVER.AUTO):
    ss = nmr.SpinSystem("H1", 9.4, [1.1, 2.3, 3.7, 5.1, 6.4], T1=3.0, T2=0.4, lindblad_solver=solver)
    for i in range(ss.n-1):
        ss.add_coupling(i, i+1, 9+i)

    sim = nmr.Simulator(ss, gate_amplitude=2500, spatial_points=1)
    nmr.evolution.clear_propagator_cache()
    started = perf_counter()
    sim.rotation_pulse(2, np.pi/3, 2500, phase=0.5)
    sim.delay(0.0002)
    runtime = perf_counter()-started

    if reference is None:
        reference = sim.rho.copy()

    error = np.linalg.norm(sim.rho-reference)/np.linalg.norm(reference-np.eye(ss.dim)/ss.dim)
    print(f"{solver:12s} {runtime:.4f} s; deviation relative to dense: {error:.3e}")
