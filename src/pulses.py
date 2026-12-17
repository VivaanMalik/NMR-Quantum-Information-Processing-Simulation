import numpy as np
from . import hamiltonian, evolution, operators, sequence

def apply_pulse(rho, spin_system, amplitude, duration, phase=0, carrier_offset=0, channel=None, history=None):
    # Evolves rho under H_tot = H_CS + H_J + H_RF, including relaxation.
    # Describes a finite-duration rectangular RF pulse.
    Htot = hamiltonian.total(spin_system, amplitude, phase, carrier_offset, channel)
    rho = evolution.evolve_relaxation(rho, Htot, duration, spin_system)

    # Collective longitudinal spin operator: Fz = Σ_i Iz_i.
    indices = (range(spin_system.n) if channel is None else spin_system.channel_spins(channel))
    Fz = sum(operators.embed(operators.Iz, i, spin_system.n) for i in indices)

    # Transforms rho back to the common rotating reference frame.
    # V = exp(-i * 2*pi * carrier_offset * duration * Fz).
    theta = 2*np.pi*carrier_offset*duration
    V = evolution.propagator(Fz, theta)

    sequence.record(history, spin_system, duration, amplitude, phase, carrier_offset, channel=channel)

    return evolution.apply_unitary(rho, V)

def apply_delay(rho, spin_system, duration, history=None):
    # Evolves rho under H_int = H_CS + H_J without RF irradiation.
    # Accounts for free precession, scalar coupling and relaxation.
    Hint = hamiltonian.internal(spin_system)

    sequence.record(history, spin_system, duration, operation="delay")

    return evolution.evolve_relaxation(rho, Hint, duration, spin_system)


def rotation_pulse(rho, spin_system, angle, amplitude, phase=0, carrier_offset=0, channel=None, history=None):
    # Calculates nominal pulse duration: t = |angle|/(2*pi*amplitude).
    # Implements the intended rotation through physical RF irradiation.
    if angle == 0:
        return rho

    indices = (np.arange(spin_system.n) if channel is None else spin_system.channel_spins(channel))
    signs = np.unique(np.sign(spin_system.gamma[indices]))

    if len(signs) != 1:
        raise ValueError("Specify a channel for mixed gamma signs")

    duration = abs(angle)/(2*np.pi*amplitude)

    if np.sign(angle)*signs[0] > 0:
        phase += np.pi

    return apply_pulse(rho, spin_system, amplitude, duration, phase, carrier_offset, channel, history)