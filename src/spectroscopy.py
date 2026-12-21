import numpy as np
from dataclasses import dataclass
from . import system, operators, state, hamiltonian, evolution

@dataclass
class ReadoutResult:
    times: np.ndarray
    raw_fid: np.ndarray
    frequencies: np.ndarray
    spectrum: np.ndarray
    processed_fid: np.ndarray
    line_broadening: float

    def __iter__(self):
        return iter((self.times, self.raw_fid, self.frequencies, self.spectrum))

    def __len__(self):
        return 4

    def __getitem__(self, index):
        return tuple(self)[index]
    
def detection_operator(spin_system:system.SpinSystem, channel): 
    # Reduced density matrix: rho_A = Tr_B(rho_AB).
    # Traces out discarded spins to obtain the retained subsystem.
    return sum(operators.embed(operators.Ip, i, spin_system.n) for i in spin_system.channel_spins(channel))

def signal(rho, detector):
    # Complex NMR signal: s(t) = Tr(rho(t)*F+).
    # Real and imaginary components represent transverse X and Y magnetization.
    return state.expectation(rho, detector)

def fid(rho, spin_system, dwell_time, time_domain_points, channel, carrier_offset=0):
    times = np.arange(time_domain_points)*dwell_time
    detector = detection_operator(spin_system, channel)
    H = hamiltonian.internal(spin_system)
    out = np.zeros(time_domain_points, dtype=complex)
    for k, t in enumerate(times):
        out[k] = signal(rho, detector)*np.exp(-2j*np.pi*carrier_offset*t)
        if k+1 < time_domain_points:
            rho = evolution.evolve(rho, H, dwell_time, spin_system)
    return times, out

def _acquisition_key(ss):
    """Parameters governing free evolution and detection; RF is not applied."""
    return (
        tuple(ss.nucleus_species), tuple(ss.gamma),
        ss.B0, tuple(ss.chemical_shifts), tuple(sorted(ss.couplings.items())),
        ss.field_offset, ss.temperature, tuple(ss.T1), tuple(ss.T2),
        ss.evolution_mode, ss.split_step,
    )

def fid_ensemble(rhos, spatial_systems, dwell_time, time_domain_points,
                 channel, carrier_offset=0):
    """Acquire the spatial mean, combining only identical local evolution models.

    Linearity permits averaging input density matrices before free evolution
    within each group. Different B0 offsets, relaxation, or Hamiltonians
    remain separate. RF calibration and B1 scale do not affect free evolution.
    """
    if len(rhos) != len(spatial_systems) or not len(rhos):
        raise ValueError("Invalid spatial ensemble")
    groups = {}
    for i, ss in enumerate(spatial_systems):
        groups.setdefault(_acquisition_key(ss), []).append(i)

    out = np.zeros(time_domain_points, dtype=complex)
    for indices in groups.values():
        ss = spatial_systems[indices[0]]
        rho = rhos[indices[0]] if len(indices) == 1 else np.mean(
            np.asarray(rhos)[indices], axis=0
        )
        times, local_fid = fid(
            rho, ss, dwell_time, time_domain_points, channel, carrier_offset
        )
        out += (len(indices) / len(rhos)) * local_fid

    return times, out

def apodize(fid_signal, dwell_time, line_broadening=0.0):
    """Return a copy of the FID with exponential line broadening (LB in Hz).

    s_LB(t) = s(t) * exp(-pi * LB * t). This is signal processing, not
    additional physical relaxation. The original FID is not modified.
    """
    lb = float(line_broadening)
    if not np.isfinite(lb) or lb < 0:
        raise ValueError("line_broadening must be finite and nonnegative (Hz)")
    dt = float(dwell_time)
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dwell_time must be finite and positive")
    signal = np.asarray(fid_signal)
    if signal.ndim != 1 or not signal.size:
        raise ValueError("FID must be a nonempty one-dimensional array")
    times = np.arange(len(signal)) * dt
    return signal * np.exp(-np.pi * lb * times)

def spectrum(fid_signal, dwell_time, n_fft=None, phase=0, *, line_broadening=0.0, return_processed=False):
    if n_fft is None:
        n_fft = 2 * len(fid_signal)
    processed = apodize(fid_signal, dwell_time, line_broadening)
    frequencies = np.fft.fftshift(np.fft.fftfreq(n_fft, d=dwell_time))

    spec = np.fft.fftshift(np.fft.fft(processed, n=n_fft))
    spec *= dwell_time * np.exp(-1j * phase)

    if return_processed:
        return frequencies, spec, processed

    return frequencies, spec

def frequency_to_ppm(frequencies, spin_system, channel):
    # Convert rotating-frame frequency offsets (Hz) to chemical
    # shifts (ppm), restoring the transmitter reference shift.
    i = spin_system.channel_spins(channel)[0]
    return (spin_system.reference_chemical_shift[i] + frequencies*1e6/spin_system.larmor_frequency[i])

def transitions(rho, spin_system, channel, carrier_offset=0):
    ss = spin_system
    energies = np.diag(hamiltonian.internal(ss)).real
    result = []
    for k in ss.channel_spins(channel):
        bit = 1 << (ss.n - 1 - int(k))
        for a in range(ss.dim):
            if a & bit:
                continue
            b = a | bit
            amplitude = rho[b, a]
            result.append({
                "spin": int(k),
                "a": format(a, f"0{ss.n}b"),
                "b": format(b, f"0{ss.n}b"),
                "hz": float((energies[a] - energies[b]) / (2*np.pi) - carrier_offset),
                "re": float(amplitude.real),
                "im": float(amplitude.imag),
            })

    return result

def add_receiver_noise(fid_signal, noise_std, rng):
    if noise_std == 0:
        return fid_signal
    noise = noise_std / np.sqrt(2) * (rng.standard_normal(fid_signal.shape) + 1j * rng.standard_normal(fid_signal.shape))
    return fid_signal + noise