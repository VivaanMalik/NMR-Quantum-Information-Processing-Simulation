"""Bell-state preparation and characterization using liquid-state NMR."""

import src as nmr

ss = nmr.SpinSystem(["H1", "C13"], 9.4, [8.02, 79.19], T1=[9.9, 18.5], T2=[3.3, 0.3])
ss.add_coupling(0, 1, 215)

sim = nmr.Simulator(ss, gate_amplitude=50000, gradient_strength=0.05, history=nmr.HISTORY.ALL_TRUE)

# Physical pseudo-pure state preparation
sim.prepare("00")

# Bell-state circuit
sim.H(0)
sim.CX(0, 1)

print("Effective populations:", sim.probabilities())
print(f"Circuit duration: {sim.time*1000:.3f} ms")

# Quantum state tomography
reconstructed = sim.tomography(1500, 32)

# Independent channel observations, spectroscopy and visualization
nmr.visualization.dashboard(
    sim,
    tomography_result=reconstructed,
    spectral_width=150,
    time_domain_points={"H1": 5120, "C13": 512},
    zero_fill={"H1": 2, "C13": 4},
    line_broadening={"H1": 0.2, "C13": 0.5},
    pre_broadening=True,
    post_broadening=True,
    filename="nmr_workbench.html"
)