import numpy as np
from . import hamiltonian, evolution, operators

# helper
def frame_rotation(spin_system, angles):
    H = sum(angles[i] * operators.embed(operators.Iz, i, spin_system.n) for i in range(spin_system.n))
    return evolution.propagator(H, 1)

def apply_pulse(rho, spin_system, target, amplitude, duration, start_time, phase=0, carrier_offset=0):
    # evolve rho under H_tot = H_CS + H_J + H_RF including relaxation
    refs = spin_system.reference_angular_frequency
    carrier_omega = (spin_system.resonance_angular_frequency(target) + 2 * np.pi * carrier_offset)

    # transmitter frame
    angles = (refs - refs[target]) * start_time
    V = frame_rotation(spin_system, angles)
    rho = evolution.apply_unitary(rho, V)

    # rf evolution
    H = hamiltonian.total(spin_system, amplitude, phase, target, carrier_omega)
    rho = evolution.evolve(rho, H, duration, spin_system)

    # back to reference frame
    angles = -angles + (carrier_omega - refs) * duration
    V = frame_rotation(spin_system, angles)

    return evolution.apply_unitary(rho, V)

def apply_delay(rho, spin_system, duration):
    # evolvs rho under H_int = H_CS + H_J w/o RF irradiation
    return evolution.evolve(rho, hamiltonian.internal(spin_system), duration, spin_system)

def rotation_pulse(rho, spin_system, target, angle, amplitude, start_time, phase=0, carrier_offset=0):
    # t = |angle|/(2*pi*amplitude).
    # implement rotation thru physical RF irradiation
    if angle < 0:
        phase += np.pi

    duration = abs(angle) / (2 * np.pi * amplitude)

    return apply_pulse(rho, spin_system, target, amplitude, duration, start_time, phase, carrier_offset)

def gradient(rho, spin_system, strength, duration, position):
    H = hamiltonian.internal(spin_system)
    H += hamiltonian.gradient(spin_system, strength, position)

    return evolution.evolve(rho, H, duration, spin_system)