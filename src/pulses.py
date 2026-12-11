import numpy as np
from . import hamiltonian
from . import evolution
from . import operators

def apply_pulse(rho, spin_system, amplitude, duration, phase=0, carrier_offset=0):
    # Evolves rho under H_tot = H_CS + H_J + H_RF, including relaxation.
    # Describes a finite-duration rectangular RF pulse.
    Htot = hamiltonian.total(spin_system, amplitude, phase, carrier_offset)
    rho = evolution.evolve_relaxation(rho, Htot, duration, spin_system)

    # Collective longitudinal spin operator: Fz = Σ_i Iz_i.
    Fz = sum(operators.embed(operators.Iz, i, spin_system.n) for i in range(spin_system.n))

    # Transforms rho back to the common rotating reference frame.
    # V = exp(-i * 2*pi * carrier_offset * duration * Fz).
    theta = 2*np.pi*carrier_offset*duration
    V = evolution.propagator(Fz, theta)

    return evolution.apply_unitary(rho, V)

def apply_delay(rho, spin_system, duration):
    # Evolves rho under H_int = H_CS + H_J without RF irradiation.
    # Accounts for free precession, scalar coupling and relaxation.
    Hint = hamiltonian.internal(spin_system)
    return evolution.evolve_relaxation(rho, Hint, duration, spin_system)


def rotation_pulse(rho, spin_system, angle, amplitude, phase=0, carrier_offset=0):
    # Calculates nominal pulse duration: t = |angle|/(2*pi*amplitude).
    # Implements the intended rotation through physical RF irradiation.
    duration = np.abs(angle) / (2*np.pi*amplitude)

    # rf direction
    if np.sign(angle)*np.sign(spin_system.gamma) > 0:
        phase += np.pi

    return apply_pulse(rho, spin_system, amplitude, duration, phase, carrier_offset)