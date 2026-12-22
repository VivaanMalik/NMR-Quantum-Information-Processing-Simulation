"""Run actual CUDA parity and timing checks on a machine with a working NVIDIA GPU."""
from time import perf_counter
import numpy as np
import src as nmr

def experiment(device, heteronuclear):
    if heteronuclear:
        ss = nmr.SpinSystem(["H1", "C13"], 9.4, [8.02, 79.19], T1=[9.9, 18.5], T2=[3.3, 0.3], device=device, lindblad_solver=nmr.LINDBLAD_SOLVER.DENSE)
        ss.add_coupling(0, 1, 215)
        sim = nmr.Simulator(ss, gate_amplitude=50000, spatial_points=201)
    else:
        ss = nmr.SpinSystem("H1", 9.4, [1.1, 2.3, 3.7, 5.1], T1=3.0, T2=0.4, device=device, lindblad_solver=nmr.LINDBLAD_SOLVER.DENSE)
        for i in range(ss.n-1):
            ss.add_coupling(i, i+1, 9+i)
        sim = nmr.Simulator(ss, gate_amplitude=12000, spatial_points=401)

    nmr.evolution.clear_propagator_cache()
    started = perf_counter()
    if heteronuclear:
        sim.prepare("00")
    sim.H(0)
    sim.CX(0, 1)
    sim.rotation_pulse(0, np.pi/2, 50000 if heteronuclear else 12000, phase=np.pi/2)
    data = sim.readout(4000, 512, channel="H1")
    if device == nmr.DEVICE.CUDA:
        cp.cuda.Device().synchronize()
    return sim.rhos.copy(), data.raw_fid.copy(), perf_counter()-started

if __name__ == "__main__":
    try:
        cp = nmr.backend.cuda()
    except RuntimeError as exc:
        print(f"CUDA test skipped: {exc}")
    else:
        for heteronuclear in (False, True):
            a, f, cpu_time = experiment(nmr.DEVICE.CPU, heteronuclear)
            b, g, gpu_time = experiment(nmr.DEVICE.CUDA, heteronuclear)
            d = a.shape[-1]
            state_error = np.linalg.norm(a-b)/max(np.linalg.norm(a-np.eye(d)/d), 1e-30)
            fid_error = np.linalg.norm(f-g)/max(np.linalg.norm(f), 1e-30)
            print(f"{'H/C PPS' if heteronuclear else '4-spin dense'}: CPU {cpu_time:.3f} s, CUDA {gpu_time:.3f} s")
            print(f"Deviation-state error {state_error:.3e}; complex FID error {fid_error:.3e}")
            assert state_error < 2e-3 and fid_error < 2e-3, "CUDA parity failure; retain CPU solver"
