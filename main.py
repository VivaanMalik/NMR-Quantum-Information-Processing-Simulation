import src as nmr
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

np.set_printoptions(precision=8, suppress=True)
mpl.rcParams['toolbar'] = 'None'

# Initialization
# Cytosine in D2O
# Based on arXiv:2412.15617, Figure 3
ss = nmr.SpinSystem(
    species="H1",
    B0=14.092,
    chemical_shifts=[7.3530, 5.8251],
    T1=[8.62, 8.56],
    T2=[3.67, 4.41],
    temperature=300
)
ss.add_coupling(0, 1, 7.16)

sim = nmr.Simulator(ss) # TE
epsilon = (4*sim.rho[0, 0].real - 1)/3

# history
states = [("Thermal equilibrium", sim.rho.copy())]

# pseudo pure state prep
sim.prepare("00")
states.append(("Preparation", sim.rho.copy()))

# circuit
sim.H(0)
states.append(("H(0)", sim.rho.copy()))

sim.CX(0, 1)
states.append(("CX(0,1)", sim.rho.copy()))

# state analysis
print("Physical density matrix:")
print(sim.rho)

print("\nEffective computational matrix:")
print(np.eye(ss.dim)/ss.dim + (sim.rho - np.eye(ss.dim)/ss.dim)/epsilon)

print("\nPhysical probabilities:")
print(sim.probabilities())

print("\nPhysical purity:")
print(sim.purity())

# visualize quantum gate evolution
nmr.visualization.plot_gate_evolution(states, epsilon=epsilon)
print("Evolution visualized")

# nonselective 90-degree readout pulse X measurement
sim.RY(np.pi/2)

# FID
SW = 1000                    # spectral half-width 
TD = 16384                   # number of complex time domain points

dwell_time = 1 / (2 * SW)    # sampling interval
points = TD
n_fft = 2 * TD               # twofold zero-filling

times, fid = sim.fid(dwell_time, points)
print("Free Induction Decay Calculated")

# FFT
frequencies, spectrum = nmr.spectroscopy.spectrum(fid, dwell_time, n_fft=32768)
ppm = nmr.spectroscopy.frequency_to_ppm(frequencies, ss)
print("Converted time domain FID into frequency domain NMR spectrum")

# spectroscopic readout
nmr.visualization.plot_spectroscopy(times, fid, ppm, spectrum, ppm=True, xlim=(5.5, 7.7), title="NMR QIP readout")
print("Plotted spectroscopic readout")

plt.show()