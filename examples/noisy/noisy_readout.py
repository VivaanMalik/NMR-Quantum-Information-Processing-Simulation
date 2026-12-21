"""Compare homogeneous and inhomogeneous readout with receiver noise."""
import numpy as np
import src as nmr

def experiment(noisy):
    ss = nmr.SpinSystem("H1", 9.4, [4.7], T1=2.0, T2=0.15)
    if noisy:
        ss.rf_amplitude_error["H1"] = 0.02
        ss.rf_phase_error["H1"] = np.deg2rad(2)
    sim = nmr.Simulator(
        ss, gate_amplitude=20000, spatial_points=31 if noisy else 1,
        field_inhomogeneity=1e-7 if noisy else 0,
        rf_inhomogeneity=0.04 if noisy else 0,
        receiver_noise=5e-8 if noisy else 0, seed=42
    )
    sim.rotation_pulse(0, np.pi/2, 20000, phase=np.pi/2)
    data = sim.readout(200, 512, channel="H1", zero_fill=4, line_broadening=1.0 if noisy else 0.0)
    return sim, data

clean, data_clean = experiment(False)
noisy, data_noisy = experiment(True)

nmr.visualization.plot_field_inhomogeneity(noisy)
nmr.visualization.plot_rf_inhomogeneity(noisy)
nmr.visualization.plot_readout({"H1": data_noisy})
nmr.visualization.compare_spectra(data_clean, data_noisy, labels=("Uniform sample", "With noise + 1 Hz LB"))
