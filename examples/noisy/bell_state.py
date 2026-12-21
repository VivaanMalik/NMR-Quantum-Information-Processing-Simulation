"""Bell correlations under RF errors, RF inhomogeneity and receiver noise."""
from copy import deepcopy
import numpy as np
import src as nmr

ss = nmr.SpinSystem(
    ["H1", "C13"], 9.4, [8.02, 79.19],
    T1=[9.9, 18.5], T2=[3.3, 0.3]
)
ss.add_coupling(0, 1, 215)
ss.rf_amplitude_error["H1"] = 0.005
ss.rf_amplitude_error["C13"] = -0.005
ss.rf_phase_error["H1"] = np.deg2rad(0.3)
ss.rf_phase_error["C13"] = np.deg2rad(-0.3)

# Linear B1 variation and receiver noise. B0 variation is demonstrated in
# noisy_readout.py; here acquisition dynamics are uniform, making long FIDs practical.
sim = nmr.Simulator(
    ss, gate_amplitude=50000, gradient_strength=0.05,
    rf_inhomogeneity=0.01, receiver_noise=5e-8, seed=42
)
sim.prepare("00")
sim.H(0)
sim.CX(0, 1)
nmr.visualization.plot_state(sim)
nmr.visualization.plot_rf_inhomogeneity(sim)

proton, carbon = deepcopy(sim), deepcopy(sim)
# Independent receiver-noise streams for separate experiments.
proton.rng = np.random.default_rng(42)
carbon.rng = np.random.default_rng(43)
proton.observation_block(channel="H1")
carbon.observation_block(channel="C13")

data = {
    "H1": proton.readout(150, 5120, zero_fill=2, channel="H1", line_broadening=.15),
    "C13": carbon.readout(150, 512, zero_fill=4, channel="C13", line_broadening=0.3),
}
nmr.visualization.plot_readout(data, imaginary=False, pre_broadening=True)
