import numpy as np
from collections.abc import Mapping
from . import hamiltonian, pulses, backend

class HISTORY:
    GATE = "gate"
    PULSE = "pulse"
    STATE = "state"
    HAMILTONIAN = "hamiltonian"

    ALL_TRUE = {"gate": True, "pulse": True, "state": True, "hamiltonian": True}
    ALL_FALSE = {"gate": False, "pulse": False, "state": False, "hamiltonian": False}

HISTORY_TYPES = (HISTORY.GATE, HISTORY.PULSE, HISTORY.STATE, HISTORY.HAMILTONIAN)

def create_history(options=None):
    if options is None:
        options = {}

    if not isinstance(options, Mapping) or set(options)-set(HISTORY_TYPES):
        raise ValueError("Unknown history type")
    if any(not isinstance(value, (bool, np.bool_)) for value in options.values()):
        raise ValueError("History flags must be Boolean")

    return {key: [] if options.get(key, False) else None for key in HISTORY_TYPES}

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

def gate_trace(history, spin_system, spatial_systems, positions, group_count=None, **metadata):
    spatial_count = len(spatial_systems)
    group_count = spatial_count if group_count is None else group_count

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
                group_sum = backend.to_numpy(rho if rho.ndim == 2 else rho.sum(axis=0))

                if k == 0:
                    sums.append(group_sum.copy())
                else:
                    sums[step] += group_sum

                if k == group_count - 1:
                    record(history, "state", operation=operation, time=start + duration, rho=sums[step]/spatial_count, **metadata)
            step += 1

        return trace

    return for_region

def apply_gate_ensemble(gate, rhos, spin_system, spatial_systems, positions, args, amplitudes, time, history=None, **metadata):
    rhos = np.asarray(rhos)

    if len(rhos) != len(spatial_systems) or not len(rhos):
        raise ValueError("Invalid spatial ensemble")

    groups = pulses.spatial_groups(spatial_systems)

    trace_for = gate_trace(history, spin_system, spatial_systems, positions, group_count=len(groups), **metadata)
    output = np.empty_like(rhos, dtype=complex)
    end_time = None

    for k, indices in enumerate(groups):
        ss = spatial_systems[indices[0]]
        selection = indices[0] if len(indices) == 1 else indices
        local = backend.execution_module(ss).asarray(rhos[selection])

        result, t = gate(local, ss, *args, amplitudes, time, trace=trace_for(k))
        output[selection] = backend.to_numpy(result)

        if end_time is None:
            end_time = t
        elif t != end_time:
            raise ValueError("Inconsistent gate duration across spatial regions")

    return output, end_time