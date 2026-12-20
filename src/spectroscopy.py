import numpy as np
from . import system
from . import operators
from . import state
from . import hamiltonian
from . import evolution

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

def spectrum(fid_signal, dwell_time, n_fft=None, phase=0):
    # Converts the time-domain FID into a frequency-domain NMR spectrum.
    # S(f) = integral[s(t)*exp(-i*2*pi*f*t) dt].
    # Includes zero-filling and zero-order phase correction.
    TD = len(fid_signal)

    if n_fft is None:
        n_fft = 2 * TD

    frequencies = np.fft.fftshift(np.fft.fftfreq(n_fft, d=dwell_time))    
    spectrum_signal = np.fft.fftshift(np.fft.fft(fid_signal, n=n_fft))
    spectrum_signal *= dwell_time * np.exp(-1j*phase)

    return frequencies, spectrum_signal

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