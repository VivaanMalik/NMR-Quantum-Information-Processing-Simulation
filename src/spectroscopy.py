import numpy as np
from scipy.integrate import solve_ivp
from . import system
from . import operators
from . import state
from . import hamiltonian
from . import evolution

def detection_operator(spin_system:system.SpinSystem): 
    return sum(operators.embed(operators.Ip, i, spin_system.n) for i in range(spin_system.n))

def signal(rho, detector):
    return state.expectation(rho, detector)

def fid(rho, spin_system:system.SpinSystem, dwell_time, points):
    time_array = dwell_time * np.linspace(0, points-1, points)
    detection_op = detection_operator(spin_system)
    Hint = hamiltonian.internal(spin_system)

    out = np.zeros(points, dtype=complex)
    collapse_ops = evolution.relaxation_operators(spin_system)

    d = spin_system.dim
    def rhs(t, y):
        return evolution.lindblad_rhs(
            y.reshape(d, d), Hint, collapse_ops
        ).ravel()

    sol = solve_ivp(
        rhs,
        (0, points*dwell_time),
        rho.astype(complex).ravel(),
        t_eval=time_array,
        method="DOP853",
        rtol=1e-9,
        atol=1e-12
    )

    if not sol.success:
        raise RuntimeError(sol.message)

    for i in range(points):
        out[i] = signal(sol.y[:, i].reshape(d, d), detection_op)

    return time_array, out

def spectrum(fid_signal, dwell_time, n_fft=None, phase=0):
    TD = len(fid_signal)

    if n_fft is None:
        n_fft = 2 * TD

    frequencies = np.fft.fftshift(np.fft.fftfreq(n_fft, d=dwell_time))    
    spectrum_signal = np.fft.fftshift(np.fft.fft(fid_signal, n=n_fft))
    spectrum_signal *= dwell_time * np.exp(-1j*phase)

    return frequencies, spectrum_signal

def frequency_to_ppm(frequencies, spin_system):
    # Convert rotating-frame frequency offsets (Hz) to chemical
    # shifts (ppm), restoring the transmitter reference shift.
    return (spin_system.reference_chemical_shift + frequencies * 1e6 / spin_system.larmor_frequency)