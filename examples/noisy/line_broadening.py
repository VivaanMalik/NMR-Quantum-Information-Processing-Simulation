"""Compare line broadening on the same noisy acquired FID."""
import numpy as np
import src as nmr

ss = nmr.SpinSystem("H1", 9.4, [4.7], T1=2.0, T2=0.3)
sim = nmr.Simulator(ss, gate_amplitude=20000, spatial_points=1,
                    receiver_noise=2e-7, seed=42)
sim.RY(np.pi/2, 0)

raw = sim.readout(100, 512, zero_fill=4, channel="H1")
t, fid, frequencies, spectrum = raw

# Apply processing to the same acquired data, without drawing noise again.
f, spec_lb = nmr.spectroscopy.spectrum(
    fid, t[1]-t[0], n_fft=len(frequencies), line_broadening=1.0
)
processed = (t, fid, f, spec_lb)

nmr.visualization.plot_readout(raw, channel="H1")
nmr.visualization.compare_spectra(
    raw, processed, channel="H1", labels=("Raw FFT", "1 Hz line broadening")
)
