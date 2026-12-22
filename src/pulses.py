import numpy as np
from . import hamiltonian, evolution, backend

# helper
def frame_rotation(spin_system, angles):
    diagonal = hamiltonian._z_diagonal(tuple(angles[i] for i in range(spin_system.n)))
    return np.diag(np.exp(-1j * diagonal))

def apply_pulse(rho, spin_system, target, amplitude, duration, start_time, phase=0, carrier_offset=0):
    if not all(np.isfinite(v) for v in (amplitude, duration, start_time, phase, carrier_offset)) or duration < 0:
        raise ValueError("Pulse parameters must be finite and duration nonnegative")
    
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
    if not np.isfinite(amplitude) or amplitude <= 0:
        raise ValueError("Rotation amplitude must be finite and positive")
    if not np.isfinite(angle):
        raise ValueError("Rotation angle must be finite")
    
    if angle < 0:
        phase += np.pi

    duration = abs(angle) / (2 * np.pi * amplitude)

    return apply_pulse(rho, spin_system, target, amplitude, duration, start_time, phase, carrier_offset)

def gradient(rho, spin_system, strength, duration, position):
    if not all(np.isfinite(v) for v in (strength, duration, position)) or duration < 0:
        raise ValueError("Gradient parameters must be finite and duration nonnegative")

    H = hamiltonian.internal(spin_system)
    H += hamiltonian.gradient(spin_system, strength, position)

    return evolution.evolve(rho, H, duration, spin_system)

def spatial_groups(spatial_systems, rf=True):
    groups = {}

    for i, ss in enumerate(spatial_systems):
        key = (
            tuple(ss.nucleus_species),
            tuple(ss.gamma),
            ss.B0,
            tuple(ss.chemical_shifts),
            tuple(ss.couplings.items()),
            ss.field_offset,
            ss.temperature,
            tuple(ss.T1),
            tuple(ss.T2),
            ss.evolution_mode,
            ss.split_step,
            ss.lindblad_solver,
            ss.device
        )

        if rf:
            key += (
                ss.rf_scale,
                tuple(ss.rf_amplitude_error.items()),
                tuple(ss.rf_phase_error.items())
            )

        groups.setdefault(key, []).append(i)

    return list(groups.values())


def apply_ensemble(rhos, spatial_systems, operation, *args, rf=True, **kwargs):
    rhos = np.asarray(rhos)

    if len(rhos) != len(spatial_systems):
        raise ValueError("Spatial ensemble size mismatch")

    result = np.empty_like(rhos, dtype=complex)

    for indices in spatial_groups(spatial_systems, rf=rf):
        ss = spatial_systems[indices[0]]
        selection = indices[0] if len(indices) == 1 else indices

        local = backend.execution_module(ss).asarray(rhos[selection])

        result[selection] = backend.to_numpy(operation(local, ss, *args, **kwargs))

    return result