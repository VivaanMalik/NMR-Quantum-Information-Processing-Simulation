"""13 (optional) — Coherent teleportation using gates in place of classical feedback."""
import numpy as np
import src as nmr

ss = nmr.SpinSystem(["H1", "C13", "F19"], 9.4, [6.2, 120, -100], 2, 0.6,
                    evolution_mode="unitary")
ss.add_coupling(0, 1, 150)
ss.add_coupling(0, 2, 130)
ss.add_coupling(1, 2, 120)
sim = nmr.Simulator(ss, initialization="pps", bitstring="000")

# 0: input, 1: Alice's ancilla, 2: receiver.
theta, phi = 0.8, 0.4
sim.RY(theta, 0)
sim.RZ(phi, 0)
psi = np.array([np.cos(theta / 2), np.exp(1j * phi) * np.sin(theta / 2)])

# Entangled resource, Bell-basis transformation, coherent corrections.
sim.H(1)
sim.CX(1, 2)
sim.CX(0, 1)
sim.H(0)
sim.CX(1, 2)
sim.CZ(0, 2)

receiver = sim.partial_trace([2])
print("Receiver logical density matrix:\n", receiver)
print("Receiver overlap:", np.vdot(psi, receiver @ psi).real)

# The receiver already has transverse coherence: acquire directly.
sim.readout(500, 2048, 2, channel="F19")
nmr.visualization.dashboard(sim, filename="examples/results/coherent_teleportation.html")

# No mid-circuit projective measurement or classical feed-forward is performed.
