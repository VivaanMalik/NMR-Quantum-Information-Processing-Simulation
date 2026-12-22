import numpy as np
from itertools import product
from . import operators, gates, spectroscopy, pulses, backend

def measurement_settings(n):
    return list(product(("I", "X", "Y"), repeat=n))

def acquire(rho, spin_system, amplitudes, time, spectral_width, time_domain_points, *, response=None):
    ss = spin_system
    xp = backend.execution_module(ss)
    rho = backend.asarray(rho, xp)
    response = backend.asarray(response, xp) if response is not None else None

    dwell_time = 1 / (2 * spectral_width)
    measurements = []

    for setting in measurement_settings(ss.n):
        r = rho.copy()
        t = time

        for i, axis in enumerate(setting):
            if axis == "X":
                r, t = gates.Rx(r, ss, np.pi/2, i, amplitudes, t)
            elif axis == "Y":
                r, t = gates.Ry(r, ss, np.pi/2, i, amplitudes, t)

        if response is None:
            _, fids = spectroscopy.fid_channels(r, ss, dwell_time, time_domain_points)
        else:
            vectors = r.reshape(r.shape[:-2] + (ss.dim**2,))
            fids = (vectors @ response).reshape(r.shape[:-2] + (len(ss.channels), time_domain_points))

        measurements.append(fids)

    return backend.to_numpy(xp.concatenate(measurements, axis=-2))

def acquisition_matrix(spin_system, spectral_width, time_domain_points, batch_size=32):
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    ss = spin_system
    d = ss.dim
    size = d*d
    dwell_time = 1 / (2 * spectral_width)
    response = np.empty((size, len(ss.channels)*time_domain_points), dtype=complex)

    for start in range(0, size, batch_size):
        end = min(start + batch_size, size)
        count = end - start
        inputs = np.zeros((count, size), dtype=complex)
        inputs[np.arange(count), np.arange(start, end)] = 1
        _, fids = spectroscopy.fid_channels(inputs.reshape(count, d, d), ss, dwell_time, time_domain_points)
        response[start:end] = fids.reshape(count, -1)

    return response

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

def measurement_matrix(spin_system, amplitudes, time, spectral_width, time_domain_points, spatial_systems=None, *, batch_size=32):
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    ss = spin_system
    d = ss.dim
    identity = np.eye(d)
    basis = pauli_basis(ss.n)
    systems = ([ss] if spatial_systems is None else spatial_systems)

    if not len(systems):
        raise ValueError("Empty spatial ensemble")

    reference = None
    matrix = None

    for indices in pulses.spatial_groups(systems):
        local_ss = systems[indices[0]]
        weight = len(indices) / len(systems)

        response = acquisition_matrix(local_ss, spectral_width, time_domain_points, batch_size)
        response = backend.execution_module(local_ss).asarray(response)
        args = (local_ss, amplitudes, time, spectral_width, time_domain_points)
        y0 = acquire(identity/d, *args, response=response).ravel()

        if matrix is None:
            reference = np.zeros_like(y0)
            matrix = np.zeros((len(y0), len(basis)), dtype=complex)

        reference += weight*y0

        for start in range(0, len(basis), batch_size):
            end = min(start + batch_size, len(basis))
            calibration = np.stack([(identity + P)/d for P in basis[start:end]])
            y = acquire(calibration, *args, response=response).reshape(end-start, -1)
            matrix[:, start:end] += weight*(y-y0).T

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
    rhos = np.asarray(rhos)
    if len(rhos) != len(spatial_systems) or not len(rhos):
        raise ValueError("Invalid spatial ensemble")

    result = None

    for indices in pulses.spatial_groups(spatial_systems):
        local_ss = spatial_systems[indices[0]]
        rho = (rhos[indices[0]] if len(indices) == 1 else rhos[indices].mean(axis=0))
        measured = acquire(rho, local_ss, amplitudes, time, spectral_width, time_domain_points)

        if result is None:
            result = np.zeros_like(measured)

        result += (len(indices)/len(rhos)) * measured

    return result