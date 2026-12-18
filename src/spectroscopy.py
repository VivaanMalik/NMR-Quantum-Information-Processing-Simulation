import numpy as np
from scipy.integrate import solve_ivp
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

def fid(rho, spin_system:system.SpinSystem, dwell_time, time_domain_points, channel, carrier_offset=0):
    # Simulates Free Induction Decay under H_int = H_CS + H_J.
    # Samples s(t) = Tr(rho(t)*F+) at t_k = k*dwell_time.
    # Includes longitudinal and transverse relaxation.

    # Sampling interval: dwell_time = 1/(2*SW), where SW is the spectral half-width.
    time_array = dwell_time * np.linspace(0, time_domain_points-1, time_domain_points)
    detection_op = detection_operator(spin_system, channel)
    Hint = hamiltonian.internal(spin_system, carrier_offset, channel)

    out = np.zeros(time_domain_points, dtype=complex)
    if spin_system.evolution_mode != "lindblad":
        for i in range(time_domain_points):
            out[i] = signal(rho, detection_op)
            if i + 1 < time_domain_points:
                rho = evolution.evolve(rho, Hint, dwell_time, spin_system)
        return time_array, out
    
    collapse_ops = evolution.relaxation_operators(spin_system)

    d = spin_system.dim
    def rhs(t, y):
        return evolution.lindblad_rhs(
            y.reshape(d, d), Hint, collapse_ops
        ).ravel()

    sol = solve_ivp(
        rhs,
        (0, time_domain_points*dwell_time),
        rho.astype(complex).ravel(),
        t_eval=time_array,
        method="DOP853",
        rtol=1e-9,
        atol=1e-12
    )

    if not sol.success:
        raise RuntimeError(sol.message)

    for i in range(time_domain_points):
        out[i] = signal(sol.y[:, i].reshape(d, d), detection_op)

    return time_array, out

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