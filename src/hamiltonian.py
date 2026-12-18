import numpy as np
from . import operators
from . import system

# All Hamiltonians are expressed in angular frequency units
# H = H_physical / hbar (rad/s).

def zeeman(spin_system:system.SpinSystem):
    # H_Z = Σ_i omega_i * Iz_i.
    n = spin_system.n
    return sum(spin_system.resonance_angular_frequency(i) * operators.embed(operators.Iz, i, n) for i in range(n))

def chemical_shift(spin_system, carrier_offset=0, channel=None):
    # H_CS = Σ_i (Omega_i - 2*pi*carrier_offset) * Iz_i.
    H = np.zeros((spin_system.dim, spin_system.dim), dtype=complex)
    for i in range(spin_system.n):
        offset = spin_system.offset(i)
        if channel is None or spin_system.nucleus_species[i] == channel:
            offset -= 2*np.pi*carrier_offset
        H += offset * operators.embed(operators.Iz, i, spin_system.n)
    return H

def coupling(spin_system:system.SpinSystem):
    # H_J = 2*pi * Σ_(i<j) J_ij * Iz_i * Iz_j.
    n = spin_system.n
    d = spin_system.dim
    hamiltonian = np.zeros((d, d), dtype=complex)
    for (i, j), Jij in spin_system.couplings.items():
            hamiltonian += Jij * (operators.embed(operators.Iz, i, n) @ operators.embed(operators.Iz, j, n))
    return hamiltonian*2*np.pi

def laboratory(spin_system:system.SpinSystem):
    # H_lab = H_Z + H_J.
    return zeeman(spin_system) + coupling(spin_system)

def internal(spin_system, carrier_offset=0, channel=None):
    # H_int = H_CS + H_J.
    return chemical_shift(spin_system, carrier_offset, channel) + coupling(spin_system)

def rf(spin_system, amplitude, phase, channel=None):
    # H_RF = omega_1 * Σ_i (Ix_i*cos(phi) + Iy_i*sin(phi)).
    H = np.zeros((spin_system.dim, spin_system.dim), dtype=complex)
    rf_op = operators.Ix*np.cos(phase) + operators.Iy*np.sin(phase)
    indices = (range(spin_system.n) if channel is None else spin_system.channel_spins(channel))

    for i in indices:
        w1 = -np.sign(spin_system.gamma[i])*2*np.pi*amplitude
        H += w1 * operators.embed(rf_op, i, spin_system.n)

    return H

def total(spin_system, amplitude, phase, carrier_offset=0, channel=None):
    # H_tot = H_CS + H_J + H_RF.
    return internal(spin_system, carrier_offset, channel) + rf(spin_system, amplitude, phase, channel)
