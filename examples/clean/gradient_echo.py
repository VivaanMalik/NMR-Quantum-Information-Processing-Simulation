"""Gradient dephasing and rephasing in a spatially sampled proton ensemble."""
import numpy as np
import src as nmr

ss = nmr.SpinSystem("H1", 9.4, [4.7], T1=3.0, T2=0.5)
sim = nmr.Simulator(
    ss, gate_amplitude=20000, gradient_strength=0.02, gradient_duration=0.001,
    history={"pulse": True, "state": True}
)
sim.rotation_pulse(0, np.pi/2, 20000, phase=np.pi/2)

sim.gradient(0.02, 0.001)
nmr.visualization.plot_spatial_phase(sim, element=(0, 1))

# Equal and opposite moments rephase a static sample, but do not undo T2 decay.
sim.gradient(-0.02, 0.001)
nmr.visualization.plot_spatial_phase(sim, element=(0, 1))
nmr.visualization.plot_gradients(sim)
nmr.visualization.plot_expectation_evolution(sim, "X", effective=False)

# Observe the rephased magnetization for just over 5*T2.
data = sim.readout(100, 512, zero_fill=4, channel="H1")
nmr.visualization.plot_readout(data)
