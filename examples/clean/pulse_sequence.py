"""Inspect the real RF and refocusing events underlying a circuit."""
import src as nmr

ss = nmr.SpinSystem(["H1", "C13"], 9.4, [8.02, 79.19], T1=[9.9, 18.5], T2=[3.3, 0.3])
ss.add_coupling(0, 1, 215)

sim = nmr.Simulator(
    ss, gate_amplitude=50000, spatial_points=1,
    history={"gate": True, "pulse": True, "state": True, "hamiltonian": True}
)

# Starts from thermal equilibrium; this is a control-sequence demonstration.
sim.H(0)
sim.CX(0, 1)
sim.RZ(0.4, 1)

nmr.visualization.plot_circuit(sim)
nmr.visualization.plot_gate_pulses(sim, 1)
nmr.visualization.plot_rf_frequency(sim)
nmr.visualization.plot_hamiltonian_at(sim, 0)
nmr.visualization.plot_population_evolution(sim, effective=False)
