import numpy as np
from . import operators
from . import system

# All Hamiltonians are expressed in angular frequency units
# H = H_physical / hbar (rad/s).

def zeeman(spin_system:system.SpinSystem):
    # H_Z = Σ_i omega_0i * Iz_i.
    n = spin_system.n
    return sum(spin_system.larmor_angular_frequency[i] * operators.embed(operators.Iz, i, n) for i in range(n))

def chemical_shift(spin_system):
    # H_CS = Σ_i omega_0i * delta_i * 1e-6 * Iz_i.
    n = spin_system.n
    return sum(spin_system.larmor_angular_frequency[i] * spin_system.chemical_shifts[i] * 1e-6 * operators.embed(operators.Iz, i, n) for i in range(n) )

def coupling(spin_system:system.SpinSystem):
    # H_J = 2*pi * Σ_(i<j) J_ij * Iz_i * Iz_j.
    n = spin_system.n
    d = spin_system.dim
    hamiltonian = np.zeros((d, d), dtype=complex)
    for (i, j), Jij in spin_system.couplings.items():
            hamiltonian += Jij * (operators.embed(operators.Iz, i, n) @ operators.embed(operators.Iz, j, n))
    return hamiltonian*2*np.pi

def laboratory(spin_system:system.SpinSystem):
    # H_lab = H_Z + H_CS + H_J.
    return zeeman(spin_system) + chemical_shift(spin_system) + coupling(spin_system) + field_inhomogeneity(spin_system)

def field_inhomogeneity(spin_system):
    return sum(spin_system.field_angular_offset(i) * operators.embed(operators.Iz, i, spin_system.n) for i in range(spin_system.n))

def internal(spin_system):
    # H_int = Σ_i (omega_i - omega_ref_i) * Iz_i + H_J.
    H_offset = sum(spin_system.offset(i) * operators.embed(operators.Iz, i, spin_system.n) for i in range(spin_system.n))
    return H_offset + coupling(spin_system) + field_inhomogeneity(spin_system)

def rf(spin_system, amplitude, phase, target):
    channel = spin_system.nucleus_species[target]
    amplitude *= (spin_system.rf_scale * (1 + spin_system.rf_amplitude_error[channel]))
    phase += spin_system.rf_phase_error[channel]
    rf_op = (np.cos(phase) * operators.Ix + np.sin(phase) * operators.Iy)
    n = spin_system.n
    return sum(2 * np.pi * amplitude * (spin_system.gamma[i]/spin_system.gamma[target]) * operators.embed(rf_op, i, n) for i in range(n))

def total(spin_system, amplitude, phase, target, carrier_omega):
    # H_tot = Σ_i (omega_i - omega_carrier) * Iz_i + H_J + H_RF.
    n = spin_system.n
    H_offset = sum((spin_system.resonance_angular_frequency(i) - carrier_omega) * operators.embed(operators.Iz, i, n) for i in range(n))

    return H_offset + coupling(spin_system) + rf(spin_system, amplitude, phase, target) + field_inhomogeneity(spin_system)

def gradient(spin_system, strength, position):
    # H_G = -G*z * Σ_i gamma_i * Iz_i.
    return -strength * position * sum(spin_system.gamma[i] * operators.embed(operators.Iz, i, spin_system.n) for i in range(spin_system.n))