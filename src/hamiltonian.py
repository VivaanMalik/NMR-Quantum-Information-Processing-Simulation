import numpy as np
from functools import lru_cache
from . import operators
from . import system

# All Hamiltonians are expressed in rad/s.

@lru_cache(maxsize=32)
def _iz_diagonals(n):
    basis = np.arange(2**n, dtype=np.uint64)

    result = np.array([
        0.5 - ((basis >> (n-1-i)) & 1)
        for i in range(n)
    ], dtype=float)

    result.setflags(write=False)

    return result

@lru_cache(maxsize=256)
def _z_diagonal(coefficients):
    z = _iz_diagonals(len(coefficients))

    result = np.zeros(z.shape[1], dtype=complex)

    for i, coefficient in enumerate(coefficients):
        result += coefficient * z[i]

    result.setflags(write=False)

    return result

@lru_cache(maxsize=128)
def _coupling_diagonal(n, couplings):
    z = _iz_diagonals(n)

    result = np.zeros(2**n, dtype=complex)

    for (i, j), Jij in couplings:
        result += Jij * z[i] * z[j]

    result *= 2 * np.pi
    result.setflags(write=False)

    return result

def _j_diagonal(ss):
    return _coupling_diagonal(ss.n, tuple(ss.couplings.items()))

def _zeeman_diagonal(ss):
    return _z_diagonal(tuple(ss.larmor_angular_frequency))

def _cs_diagonal(ss):
    return _z_diagonal(tuple(ss.larmor_angular_frequency * ss.chemical_shifts * 1e-6))

def _field_diagonal(ss):
    return _z_diagonal(tuple(ss.field_angular_offset(i) for i in range(ss.n)))

def _offset_diagonal(ss):
    return _z_diagonal(tuple(ss.offset(i) for i in range(ss.n)))

def zeeman(spin_system: system.SpinSystem):
    return np.diag(_zeeman_diagonal(spin_system))

def chemical_shift(spin_system):
    return np.diag(_cs_diagonal(spin_system))

def coupling(spin_system: system.SpinSystem):
    return np.diag(_j_diagonal(spin_system))

def laboratory(spin_system: system.SpinSystem):
    ss = spin_system
    return np.diag(_zeeman_diagonal(ss) + _cs_diagonal(ss) + _j_diagonal(ss) + _field_diagonal(ss))

def field_inhomogeneity(spin_system):
    return np.diag(_field_diagonal(spin_system))

def internal(spin_system):
    ss = spin_system
    return np.diag(_offset_diagonal(ss) + _j_diagonal(ss) + _field_diagonal(ss))

def rf(spin_system, amplitude, phase, target):
    channel = spin_system.nucleus_species[target]
    amplitude *= (spin_system.rf_scale * (1 + spin_system.rf_amplitude_error[channel]))
    phase += spin_system.rf_phase_error[channel]
    rf_op = (np.cos(phase) * operators.Ix + np.sin(phase) * operators.Iy)
    n = spin_system.n
    return sum(2 * np.pi * amplitude * (spin_system.gamma[i] / spin_system.gamma[target]) * operators.embed(rf_op, i, n) for i in range(n))

def total(spin_system, amplitude, phase, target, carrier_omega):
    ss = spin_system
    offset = _z_diagonal(tuple( ss.resonance_angular_frequency(i) - carrier_omega for i in range(ss.n)))
    return np.diag(offset + _j_diagonal(ss) + _field_diagonal(ss)) + rf(ss, amplitude, phase, target)

def gradient(spin_system, strength, position):
    return np.diag(-strength * position * _z_diagonal(tuple(spin_system.gamma)))