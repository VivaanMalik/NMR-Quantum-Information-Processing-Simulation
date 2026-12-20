"""Physical PPS preparation, a Bell-like experiment, tomography and observation."""
import src as nmr

ss = nmr.SpinSystem(
    ["H1", "C13"], 9.4, [8.02, 79.19],
    T1=[9.9, 18.5], T2=[3.3, 0.3],
    evolution_mode=nmr.EVOLUTION_MODE.EXPONENTIAL,  # Faster optional splitting
    split_step=0.0001
)
ss.add_coupling(0, 1, 215)
sim = nmr.Simulator(
    ss, gate_amplitude=50000, spatial_points=401,
    history={key: True for key in ("gate", "pulse", "state", "hamiltonian")}
)
sim.prepare("00")
sim.H(0)
sim.CX(0, 1)
reference = sim.rho.copy()
reference_time = sim.time
reconstructed = sim.tomography(1500, 16)
print("Effective computational-basis diagonal:", sim.probabilities())

sim.observation_block()
data = sim.readout(1500, 32, zero_fill=8)
nmr.visualization.dashboard(
    sim, readout=data, rho=reference, tomography_result=reconstructed,
    acquisition_rho=sim.rho, reference_time=reference_time,
    observation_start=reference_time, observation_end=sim.time,
    spectral_width=1500, filename="bell_state.html"
)
