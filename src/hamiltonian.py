import numpy as np
from . import operators
from . import system

# All Hamiltonians are expressed in angular frequency units:
# H = H_physical / hbar (rad/s).

def zeeman(spin_system:system.SpinSystem):
    # H_Z = Σ_i omega_i * Iz_i.
    # describes the interaction with the static magnetic field, including chemical shielding in the laboratory frame.
    n = spin_system.n
    return sum(spin_system.resonance_angular_frequency(i) * operators.embed(operators.Iz, i, n) for i in range(n))

def chemical_shift(spin_system, carrier_offset=0):
    # H_CS = Σ_i (Omega_i - 2*pi*carrier_offset) * Iz_i.
    # describes resonance offset evolution relative to the RF carrier.
    n = spin_system.n
    return sum((spin_system.offset(i) - 2*np.pi*carrier_offset) * operators.embed(operators.Iz, i, n) for i in range(n))

def coupling(spin_system:system.SpinSystem):
    # H_J = 2*pi * Σ_(i<j) J_ij * Iz_i * Iz_j.
    # describes scalar coupling under the weak-coupling approximation.
    n = spin_system.n
    d = spin_system.dim
    hamiltonian = np.zeros((d, d), dtype=complex)
    for (i, j), Jij in spin_system.couplings.items():
            hamiltonian += Jij * (operators.embed(operators.Iz, i, n) @ operators.embed(operators.Iz, j, n))
    return hamiltonian*2*np.pi

def laboratory(spin_system:system.SpinSystem):
    # H_lab = H_Z + H_J.
    # static laboratory-frame Hamiltonian used for thermal equilibrium.
    return zeeman(spin_system) + coupling(spin_system)

def internal(spin_system, carrier_offset=0):
    # H_int = H_CS + H_J.
    # governs free evolution in the rotating frame without RF irradiation.
    return chemical_shift(spin_system, carrier_offset) + coupling(spin_system)

def rf(spin_system, amplitude, phase):
    # H_RF = omega_1 * Σ_i (Ix_i*cos(phi) + Iy_i*sin(phi)).
    # describes the RF interaction with all homonuclear spins, where omega_1 = -gamma*B1 = -sign(gamma)*2*pi*amplitude.
    w1 = -np.sign(spin_system.gamma)*2*np.pi*amplitude
    hamiltonian = np.zeros((spin_system.dim, spin_system.dim), dtype=complex)
    n = spin_system.n

    rf_op = operators.Ix*np.cos(phase) + operators.Iy*np.sin(phase)

    for i in range(n):
        # embed is linear
        # hamiltonian += operators.embed(operators.Ix, i, n)*np.cos(phase) + operators.embed(operators.Iy, i, n)*np.sin(phase)
        hamiltonian += operators.embed(rf_op, i, n)

    hamiltonian*=w1
    return hamiltonian

def total(spin_system, amplitude, phase, carrier_offset=0):
    # H_tot = H_CS + H_J + H_RF.
    # Governs spin evolution during finite-duration RF pulses, accounting for resonance offsets and coupling simultaneously.
    return internal(spin_system, carrier_offset) + rf(spin_system, amplitude, phase)
