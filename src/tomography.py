import numpy as np
from itertools import product
from . import operators, gates, spectroscopy

def measurement_settings(n):
    return list(product(("I", "X", "Y"), repeat=n))

def acquire(rho, spin_system, amplitudes, time, spectral_width, time_domain_points):
    ss = spin_system
    dwell_time = 1/(2*spectral_width)
    measurements = []
    for setting in measurement_settings(ss.n):
        r = rho.copy()
        t = time

        for i, axis in enumerate(setting):
            if axis == "X":
                r, t = gates.Rx(r, ss, np.pi/2, i, amplitudes, t)
            elif axis == "Y":
                r, t = gates.Ry(r, ss, np.pi/2, i, amplitudes, t)

        for channel in ss.channels:
            _, fid_signal = spectroscopy.fid(r, ss, dwell_time, time_domain_points, channel)
            measurements.append(fid_signal)

    return np.asarray(measurements)

def pauli_basis(n):
    single = [np.eye(2), operators.X, operators.Y, operators.Z]
    basis = []

    for indices in product(range(4), repeat=n):
        if not any(indices):
            continue

        P = np.array([[1]], dtype=complex)
        for i in indices:
            P = np.kron(P, single[i])
        basis.append(P)

    return basis

def measurement_matrix(spin_system, amplitudes, time, spectral_width, time_domain_points, spatial_systems=None):
    ss = spin_system
    d = ss.dim
    identity = np.eye(d)
    basis = pauli_basis(ss.n)

    def response(rho):
        if spatial_systems is None:
            return acquire(rho, ss, amplitudes, time, spectral_width, time_domain_points).ravel()
        return acquire_ensemble([rho]*len(spatial_systems), spatial_systems, amplitudes, time, spectral_width, time_domain_points).ravel()

    reference = response(identity/d)

    matrix = np.column_stack([
        response((identity + P)/d) - reference
        for P in basis
    ])

    return matrix, reference, basis

def reconstruct(measurements, matrix, reference, basis):
    signal = measurements.ravel() - reference
    A = np.vstack([matrix.real, matrix.imag])
    b = np.concatenate([signal.real, signal.imag])
    coefficients, _, rank, singular_values = np.linalg.lstsq(A, b, rcond=1e-10)

    if rank < len(basis):
        raise ValueError("Tomography measurements are incomplete")

    d = basis[0].shape[0]
    rho = np.eye(d, dtype=complex)
    for coefficient, P in zip(coefficients, basis):
        rho += coefficient * P

    return rho/d

def acquire_ensemble(rhos, spatial_systems, amplitudes, time, spectral_width, time_domain_points):
    return np.mean([
        acquire(rho, ss, amplitudes, time, spectral_width, time_domain_points )
        for rho, ss in zip(rhos, spatial_systems)
    ], axis=0)