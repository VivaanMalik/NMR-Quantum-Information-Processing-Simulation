"""08 — Use delay and RX to reverse chemical-shift dephasing."""
import numpy as np
import src as nmr

ss = nmr.SpinSystem("H1", 9.4, [6.2, 6.6], 2, 0.6,
                    evolution_mode="exponential")
sim = nmr.Simulator(ss)
tau = 0.004

for refocus in (False, True):
    sim.reset()
    sim.RY(np.pi / 2)
    sim.delay(tau)
    if refocus:
        sim.RX(np.pi)
    sim.delay(tau)

    # Acquire the transverse state at the intended echo time.
    sim.readout(500, 2048, 2)
    print("Refocused:", refocus, "spin-0 Bloch vector:", sim.bloch_vector(0, effective=False).ravel())
    nmr.visualization.dashboard(sim, filename=f"examples/results/spin_echo_{refocus}.html")

# The echo reverses static offset evolution, not intrinsic T2 relaxation.
