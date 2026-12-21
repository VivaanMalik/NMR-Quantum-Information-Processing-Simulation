"""Prepare a physical PPS and observe each channel in its own experiment."""
from copy import deepcopy
import src as nmr

ss = nmr.SpinSystem(
    ["H1", "C13"], 9.4, [8.02, 79.19],
    T1=[9.9, 18.5], T2=[3.3, 0.3]
)
ss.add_coupling(0, 1, 215)

# Automatic spatial sampling; smaller gradient moment for this demonstration.
sim = nmr.Simulator(ss, gate_amplitude=50000, gradient_strength=0.05)
sim.prepare("00")
sim.H(0)
sim.CX(0, 1)

print("Effective basis populations:", sim.probabilities())

# Reconstruct before applying destructive observation pulses.
reconstructed = sim.tomography(500, 32)
nmr.visualization.plot_tomography(reconstructed, epsilon=sim.epsilon)

proton = deepcopy(sim)
carbon = deepcopy(sim)
proton.observation_block(channel="H1")
carbon.observation_block(channel="C13")

# Peaks are at ±J/2 = ±107.5 Hz. SW is the half-bandwidth.
# T_acq = TD/(2*SW): acquire for at least 5*T2 on each channel.
data = {
    "H1": proton.readout(150, 5120, zero_fill=2, channel="H1"),
    "C13": carbon.readout(150, 512, zero_fill=4, channel="C13")
}
nmr.visualization.plot_readout(data, imaginary=False)
nmr.visualization.plot_fid_envelope(data)
