"""01 — Create a spin system, initialize thermal equilibrium and acquire a spectrum."""
import src as nmr

ss = nmr.SpinSystem("H1", 9.4, 4.7, T1=2.0, T2=0.6,
                    evolution_mode="exponential")
sim = nmr.Simulator(ss, initialization="thermal")

print("Physical equilibrium populations:", sim.probabilities(effective=False))
print("Polarization:", sim.epsilon)

# A 90-degree Y pulse converts longitudinal magnetization into a signal.
# excite=True applies it on a copy, so sim.rho is still the thermal state.
times, fid, frequencies, spectrum = sim.readout(100, 1024, 2, ppm=True, excite=True)
print("Initial complex FID:", fid[0])

nmr.visualization.dashboard(sim, filename="examples/results/thermal_equilibrium.html")
