"""Local, read-only NMR results workbench. No web server or frontend dependency."""
import json
from pathlib import Path
import webbrowser

import numpy as np
from scipy.signal import find_peaks

from . import hamiltonian


def _complex(values):
    values = np.asarray(values, dtype=complex)
    return {"re": values.real.tolist(), "im": values.imag.tolist()}


def _event(event):
    return {
        "type": str(event["type"]),
        "gate": str(event.get("gate", event["type"])),
        **{key: float(event.get(key, 0)) for key in (
            "start", "end", "duration", "amplitude", "phase", "carrier_offset"
        )},
        "hamiltonians": {key: _complex(value) for key, value in event.items()
                         if key.startswith("H_") and value is not None},
    }


def _acquisition(readout, ss, ppm, carrier_offset, phase):
    if readout is None:
        return None
    times, fid, frequencies, spectrum = map(np.asarray, readout)
    if (times.ndim != 1 or fid.shape != times.shape or times.size < 2
            or frequencies.ndim != 1 or spectrum.shape != frequencies.shape
            or frequencies.size < 2):
        raise ValueError("Expected readout=(times, fid, frequencies, spectrum), with matching 1D arrays.")
    if not all(np.all(np.isfinite(x)) for x in (times, fid, frequencies, spectrum)):
        raise ValueError("Readout contains non-finite samples.")
    dwell = float(times[1] - times[0])
    if dwell <= 0 or not np.allclose(np.diff(times), dwell, rtol=1e-6, atol=1e-12):
        raise ValueError("The FID must be uniformly sampled in increasing time.")
    sw = 1 / (2 * dwell)
    f0 = float(ss.larmor_frequency)
    hz = frequencies * f0 / 1e6 - carrier_offset if ppm else frequencies
    order = np.argsort(hz)
    hz, spectrum = hz[order], spectrum[order]
    magnitude = np.abs(spectrum)
    peak_max = float(magnitude.max())
    peaks = []
    if peak_max > 0:
        indices, _ = find_peaks(magnitude, height=.05 * peak_max,
                                prominence=.025 * peak_max)
        if not len(indices):
            indices = np.array([np.argmax(magnitude)])
        peaks = sorted(sorted(indices.tolist(), key=lambda i: magnitude[i], reverse=True)[:24],
                       key=lambda i: hz[i], reverse=f0 > 0)
    # A conservative bound includes the maximum weak-coupling splitting.
    outside = []
    for i in range(ss.n):
        width = sum(abs(ss.get_coupling(i, j)) / 2 for j in range(ss.n) if j != i)
        if abs(ss.offset(i)/(2*np.pi) - carrier_offset) + width >= sw:
            outside.append(str(i))
    warning = ("Possible aliasing: expected transition range for spin(s) " + ", ".join(outside)
               + " reaches outside the acquisition bandwidth. Adjust SW or carrier offset in Python.") if outside else ""
    return dict(times=times.tolist(), fid=_complex(fid), hz=hz.tolist(),
                spectrum=_complex(spectrum), peaks=peaks, sw=sw, dwell=dwell,
                carrier_offset=float(carrier_offset), phase=float(phase),
                fid_max=float(np.abs(fid).max()), spectrum_max=peak_max, alias_warning=warning)


def _capture(sim, readout, ppm, carrier_offset, phase, rho):
    ss = sim.spin_system
    physical = np.asarray(sim.rho if rho is None else rho, dtype=complex)
    if physical.shape != (ss.dim, ss.dim):
        raise ValueError("State snapshot does not match the spin system dimension.")
    identity = np.eye(ss.dim) / ss.dim
    deviation = physical - identity
    epsilon = getattr(sim, "epsilon", None)
    effective = None
    if epsilon is not None and np.isfinite(epsilon) and abs(epsilon) > 1e-15:
        effective = identity + deviation / epsilon
    elif epsilon is None and rho is None and hasattr(sim, "rho_eff"):
        candidate = np.asarray(sim.rho_eff)
        if np.all(np.isfinite(candidate)):
            effective = candidate
    states = dict(physical=_complex(physical), deviation=_complex(deviation),
                  effective=None if effective is None else _complex(effective))
    terms = {"H_lab": hamiltonian.laboratory(ss), "H_zeeman": hamiltonian.zeeman(ss),
             "H_cs": hamiltonian.chemical_shift(ss), "H_J": hamiltonian.coupling(ss),
             "H_internal": hamiltonian.internal(ss)}
    branches = [{"name": "Main sequence", "events": [_event(e) for e in getattr(sim, "history", [])]}]
    preparation = getattr(sim, "preparation_history", {}) or {}
    for i, history in enumerate(preparation.get("experiments", [])):
        branches.append({"name": f"Preparation experiment {i+1}", "events": [_event(e) for e in history]})
    if preparation.get("basis_rotation"):
        branches.append({"name": "Preparation basis rotation", "events": [_event(e) for e in preparation["basis_rotation"]]})
    species = str(ss.nucleus_species)
    system = dict(n=int(ss.n), species=species, B0=float(ss.B0),
                  temperature=float(ss.temperature), larmor_frequency=float(ss.larmor_frequency),
                  spins=[dict(species=species, shift=float(ss.chemical_shifts[i]),
                              T1=float(ss.T1[i]), T2=float(ss.T2[i]),
                              offset=float(ss.offset(i)/(2*np.pi))) for i in range(ss.n)],
                  couplings=[[float(ss.get_coupling(i,j)) for j in range(ss.n)] for i in range(ss.n)])
    return dict(states=states, epsilon=None if epsilon is None else float(epsilon),
                purity=float(np.trace(physical @ physical).real), system=system, branches=branches,
                hamiltonians={k: _complex(v) for k,v in terms.items()},
                energy_levels=(np.linalg.eigvalsh(terms["H_internal"])/(2*np.pi)).tolist(),
                acquisition=_acquisition(readout, ss, ppm, carrier_offset, phase))


def dashboard(sim, readout=None, *, ppm=False, carrier_offset=0, phase=0,
              rho=None, filename="nmr_workbench.html", open_browser=True):
    """Capture an experiment as a self-contained HTML file and optionally open it.

    Pass the same ppm, carrier_offset (Hz), and phase (radians) used by readout().
    rho optionally selects a pre-readout state snapshot; otherwise use sim.rho.
    The viewer never runs the experiment again or changes the simulator.
    """
    data = _capture(sim, readout, ppm, carrier_offset, phase, rho)
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_name("workbench.html").read_text(encoding="utf-8")
    path = Path(filename).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template.replace("__NMR_PAYLOAD__", payload, 1), encoding="utf-8")
    if open_browser:
        webbrowser.open(path.as_uri())
    return path
