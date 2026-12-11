import numpy as np
from . import hamiltonian
from . import evolution
from . import operators

def apply_pulse(rho, spin_system, amplitude, duration, phase=0, carrier_offset=0):
    Htot = hamiltonian.total(spin_system, amplitude, phase, carrier_offset)
    rho = evolution.evolve_relaxation(rho, Htot, duration, spin_system)

    Fz = sum(operators.embed(operators.Iz, i, spin_system.n) for i in range(spin_system.n))

    # rot frame
    theta = 2*np.pi*carrier_offset*duration
    V = evolution.propagator(Fz, theta)

    return evolution.apply_unitary(rho, V)

def apply_delay(rho, spin_system, duration):
    Hint = hamiltonian.internal(spin_system)
    return evolution.evolve_relaxation(rho, Hint, duration, spin_system)


def rotation_pulse(rho, spin_system, angle, amplitude, phase=0, carrier_offset=0):

    duration = np.abs(angle) / (2*np.pi*amplitude)

    # rf direction
    if np.sign(angle)*np.sign(spin_system.gamma) > 0:
        phase += np.pi

    return apply_pulse(rho, spin_system, amplitude, duration, phase, carrier_offset)