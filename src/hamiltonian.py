import numpy as np
from . import operators
from . import system

def zeeman(spin_system:system.SpinSystem):
    n = spin_system.n
    return sum(spin_system.resonance_angular_frequency(i) * operators.embed(operators.Iz, i, n) for i in range(n))

def chemical_shift(spin_system, carrier_offset=0):
    n = spin_system.n
    return sum((spin_system.offset(i) - 2*np.pi*carrier_offset) * operators.embed(operators.Iz, i, n) for i in range(n))

def coupling(spin_system:system.SpinSystem):
    n = spin_system.n
    d = spin_system.dim
    hamiltonian = np.zeros((d, d), dtype=complex)
    for (i, j), Jij in spin_system.couplings.items():
            hamiltonian += Jij * (operators.embed(operators.Iz, i, n) @ operators.embed(operators.Iz, j, n))
    return hamiltonian*2*np.pi

def laboratory(spin_system:system.SpinSystem):
    return zeeman(spin_system) + coupling(spin_system)

def internal(spin_system, carrier_offset=0):
    return chemical_shift(spin_system, carrier_offset) + coupling(spin_system)

def rf(spin_system, amplitude, phase):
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
    return internal(spin_system, carrier_offset) + rf(spin_system, amplitude, phase)
