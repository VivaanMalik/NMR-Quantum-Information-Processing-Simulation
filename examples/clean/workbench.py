"""Keep the existing workbench available for a recorded thermal experiment."""
import src as nmr

ss = nmr.SpinSystem(["H1", "C13"], 9.4, [8.02, 79.19], T1=[9.9, 18.5], T2=[3.3, 0.3])
ss.add_coupling(0, 1, 215)
sim = nmr.Simulator(
    ss, gate_amplitude=50000, spatial_points=1,
    history={k: True for k in ("gate", "pulse", "state", "hamiltonian")}
)
sim.H(0)
sim.CX(0, 1)

reference = sim.rho.copy()
reference_time = sim.time
reconstructed = sim.tomography(500, 16)
# No gradient here: use uniform-sample direct excitation/readout.
data = {
    "H1": sim.readout(150, 5120, zero_fill=2, channel="H1"),
    "C13": sim.readout(150, 512, zero_fill=4, channel="C13")
}

nmr.visualization.dashboard(
    sim, readout=data, rho=reference,
    tomography_result=reconstructed, acquisition_rho=sim.rho,
    reference_time=reference_time, spectral_width=150,
    filename="nmr_workbench.html"
)
