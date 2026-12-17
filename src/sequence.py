import json
from . import hamiltonian

def record(history, spin_system, duration, amplitude=0, phase=0, carrier_offset=0, operation="pulse", channel=None):

    if history is None:
        return

    start = history[-1]["end"] if history else 0

    H_lab = hamiltonian.laboratory(spin_system)
    H_zeeman = hamiltonian.zeeman(spin_system)
    H_cs = hamiltonian.chemical_shift(spin_system)
    H_J = hamiltonian.coupling(spin_system)
    H_internal = H_cs + H_J

    H_offset = (hamiltonian.chemical_shift(spin_system, carrier_offset, channel) - H_cs) # carrier frequency offset contribution

    H_rf = hamiltonian.rf(spin_system, amplitude, phase, channel)
    H_total = H_internal + H_offset + H_rf

    history.append({
        "channel": channel,
        "type": operation,
        "start": start,
        "end": start + duration,
        "duration": duration,
        "amplitude": amplitude,
        "phase": phase,
        "carrier_offset": carrier_offset,
        "H_lab": H_lab,
        "H_zeeman": H_zeeman,
        "H_cs": H_cs,
        "H_J": H_J,
        "H_offset": H_offset,
        "H_internal": H_internal,
        "H_rf": H_rf,
        "H_total": H_total
    })

def save(history, filename):
    keys = ("amplitude", "duration", "phase", "carrier_offset")

    data = [
        {
            "channel": event.get("channel"),
            "type": event["type"],
            "gate": event.get("gate", event["type"]),
            **{key: float(event[key]) for key in keys}
        }
        for event in history
    ]

    with open(filename, "w") as f:
        json.dump(data, f, indent=4)


def load(filename):
    with open(filename, "r") as f:
        return json.load(f)