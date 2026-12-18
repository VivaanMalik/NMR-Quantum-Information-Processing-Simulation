"""05 — Control an RF pulse directly: amplitude, duration, phase and carrier."""
import numpy as np
import src as nmr

ss = nmr.SpinSystem("H1", 9.4, [4.7], 2, 0.6,
                    evolution_mode="exponential")
sim = nmr.Simulator(ss)

amplitude = 100  # Hz (nutation-frequency magnitude)
duration = 1 / (4 * amplitude)  # nominal 90-degree pulse
for offset in (0, 100, 400):
    sim.reset()
    # For positive gamma, this raw RF phase gives a positive Y rotation.
    sim.apply_pulse(amplitude, duration, phase=-np.pi / 2,
                    carrier_offset=offset, channel="H1")
    # Receiver remains centered at the reference, not the pulse carrier.
    _, fid, _, _ = sim.readout(500, 1024, 2)
    print(f"Pulse offset {offset:3d} Hz: |FID(0)| = {abs(fid[0]):.6g}")
    nmr.visualization.dashboard(sim, filename=f"examples/results/off_resonance_{offset}Hz.html")
