import numpy as np
from . import hamiltonian

class HISTORY:
    GATE = "gate"
    PULSE = "pulse"
    STATE = "state"
    HAMILTONIAN  = "hamiltonian"
    ALL_TRUE = {"gate": True, "pulse": True, "state": True, "hamiltonian": True}

HISTORY_TYPES = (HISTORY.GATE, HISTORY.PULSE, HISTORY.STATE, HISTORY.HAMILTONIAN)

def create_history(options=None):
    if options is None:
        options = {}

    return {
        key: [] if options.get(key, False) else None
        for key in HISTORY_TYPES
    }

def enabled(history, key):
    return history is not None and history[key] is not None

def record(history, key, **data):
    if enabled(history, key):
        history[key].append(data)

def clear(history):
    for key in HISTORY_TYPES:
        if enabled(history, key):
            history[key].clear()

def record_pulse(history, spin_system, operation, start, duration, **data):
    if not enabled(history, "pulse"):
        return

    if operation == "rf":
        target = data["target"]
        data["channel"] = spin_system.nucleus_species[target]
        data["carrier_frequency"] = (spin_system.resonance_frequency(target) + data["carrier_offset"])

    record(history, "pulse", operation=operation, start=start, end=start + duration, duration=duration, **data)

def record_state(history, operation, time, rhos, **data):
    if not enabled(history, "state"):
        return

    record(history, "state", operation=operation, time=time, rho=rhos.mean(axis=0), **data)

def record_hamiltonian(history, spatial_systems, positions, operation, start, duration, **data ):
    if not enabled(history, "hamiltonian"):
        return

    def calculate(ss, z):
        H_internal = hamiltonian.internal(ss)
        H_rf = np.zeros_like(H_internal)
        H_gradient = np.zeros_like(H_internal)
        H_total = H_internal.copy()

        if operation == "rf":
            target = data["target"]
            amplitude = data["amplitude"]
            phase = data["phase"]

            carrier = (ss.resonance_angular_frequency(target) + 2*np.pi*data["carrier_offset"])
            H_rf = hamiltonian.rf(ss, amplitude, phase, target)
            H_total = hamiltonian.total(ss, amplitude, phase, target, carrier)

        elif operation == "gradient":
            H_gradient = hamiltonian.gradient(ss, data["strength"], z)
            H_total += H_gradient

        return {
            "H_lab": hamiltonian.laboratory(ss),
            "H_zeeman": hamiltonian.zeeman(ss),
            "H_cs": hamiltonian.chemical_shift(ss),
            "H_J": hamiltonian.coupling(ss),
            "H_inhomogeneity": hamiltonian.field_inhomogeneity(ss),
            "H_internal": H_internal,
            "H_rf": H_rf,
            "H_gradient": H_gradient,
            "H_total": H_total
        }

    record(
        history,
        "hamiltonian",
        operation=operation,
        start=start,
        end=start + duration,
        duration=duration,
        z_first=positions[0],
        z_last=positions[-1],
        first=calculate(spatial_systems[0], positions[0]),
        last=calculate(spatial_systems[-1], positions[-1]),
        **data
    )

def record_operation(history, spin_system, spatial_systems, positions, operation, start, duration, **data):
    record_pulse(history, spin_system, operation, start, duration, **data)
    record_hamiltonian(history, spatial_systems, positions, operation, start, duration, **data)

def gate_trace(history, spin_system, spatial_systems, positions, **metadata):
    spatial_count = len(spatial_systems)
    save_hamiltonian = enabled(history, "hamiltonian")
    save_state = enabled(history, "state")
    save_pulse = enabled(history, "pulse")
    sums = []

    def for_region(k):
        if not save_state and (not (save_pulse or save_hamiltonian) or k != 0):
            return None
        step = 0

        def trace(operation, start, duration, rho, **data):
            nonlocal step
            if k == 0:
                record_operation(history, spin_system, spatial_systems, positions, operation, start, duration, **metadata, **data)
            if save_state:
                if k == 0:
                    sums.append(rho.copy())
                else:
                    sums[step] += rho
                if k == spatial_count - 1:
                    record(history, "state", operation=operation, time=start + duration, rho=sums[step]/spatial_count, **metadata)

            step += 1
        return trace
    
    return for_region
    