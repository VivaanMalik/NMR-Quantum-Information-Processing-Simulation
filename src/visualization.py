"""Offline NMR-QIP visualization.

Only reads the current Simulator and explicitly supplied acquisition results.
No physical evolution, preparation, tomography or readout is run by the viewer.
Place this file and workbench.html next to simulator.py in the src package.
"""
from __future__ import annotations

import json
from pathlib import Path
import webbrowser
from collections.abc import Mapping

import numpy as np
from scipy.signal import find_peaks

from . import hamiltonian, spectroscopy

_HISTORY_KEYS = ("gate", "pulse", "state", "hamiltonian")


def _matrix(value, *, shape=None, label="matrix"):
    a = np.asarray(value, dtype=complex)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] == 0:
        raise ValueError(f"{label} must be a nonempty square matrix")
    if shape is not None and a.shape != shape:
        raise ValueError(f"{label} must have shape {shape}, got {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"{label} contains nonfinite values")
    return a


def _complex(a):
    a = np.asarray(a, dtype=complex)
    return {"re": a.real.tolist(), "im": a.imag.tolist()}


def _plain(value):
    """Convert history metadata to JSON without changing history in the simulator."""
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _complex(value) if np.iscomplexobj(value) else value.tolist()
    if isinstance(value, complex):
        return {"re": value.real, "im": value.imag}
    return value


def _finite(value, name):
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _epsilon(sim):
    if sim.epsilon is None:
        return None
    e = float(sim.epsilon)
    return e if np.isfinite(e) and abs(e) >= 1e-15 else None


def _basis_labels(d):
    if d & (d - 1) == 0:
        n = max(1, d.bit_length() - 1)
        return [format(i, f"0{n}b") for i in range(d)]
    return [str(i) for i in range(d)]


def plotmatrix(matin, *, title=None, theme="light", limit=None, filename=None,
               show=False):
    """Real and imaginary signed 3-D bar plots, adapted from qip_helper.plotmatrix.

    Row and column axes follow the actual matrix indices. Both plots have the
    same symmetric zero-centered z limits. Returns the Matplotlib Figure; the
    caller may display, save or close it. Matplotlib is imported lazily.
    """
    import matplotlib.pyplot as plt

    a = _matrix(matin)
    if theme not in ("light", "dark"):
        raise ValueError("theme must be 'light' or 'dark'")
    d = len(a)
    labels = _basis_labels(d)
    actual_max = max(np.abs(a.real).max(), np.abs(a.imag).max())
    zmax = max(float(actual_max), 1e-15) if limit is None else _finite(limit, "limit")
    if zmax <= 0 or zmax < actual_max:
        raise ValueError("limit must be positive and must not clip the data")
    dark = theme == "dark"
    bg, ink, grid = ("#3b3b3b", "#e3e3e3", "#575757") if dark else ("#ffffff", "#263340", "#dce2e7")
    positive, negative = ("#74b5e9", "#ce856d") if dark else ("#4c86b5", "#be6954")
    x, y = np.meshgrid(np.arange(d), np.arange(d))
    x, y = x.ravel(), y.ravel()
    # Center tick marks in the bars and retain the exact sign of each height.
    tick_idx = np.unique(np.linspace(0, d - 1, min(d, 12), dtype=int))
    fig = plt.figure(figsize=(11, 5.2), facecolor=bg, layout="constrained")
    for i, (part, name) in enumerate(((a.real, "Real"), (a.imag, "Imaginary")), 1):
        ax = fig.add_subplot(1, 2, i, projection="3d", facecolor=bg)
        v = part.ravel()
        nonzero = v != 0
        if nonzero.any():
            ax.bar3d(x[nonzero], y[nonzero], np.zeros(nonzero.sum()),
                 0.8, 0.8, v[nonzero],
                 color=np.where(v[nonzero] < 0, negative, positive),
                 edgecolor=bg, linewidth=.28, shade=True)
        ax.set_xlim(-.12, d)
        ax.set_ylim(-.12, d)
        ax.set_zlim(-zmax, zmax)
        ax.set_xticks(tick_idx + .4, [labels[j] for j in tick_idx])
        ax.set_yticks(tick_idx + .4, [labels[j] for j in tick_idx])
        ax.set_zticks([-zmax, 0, zmax], [f"{-zmax:.3g}", "0", f"{zmax:.3g}"])
        ax.set_xlabel("Column basis", color=ink)
        ax.set_ylabel("Row basis", color=ink)
        ax.set_title(name, color=ink)
        ax.tick_params(colors=ink, labelsize=8)
        ax.view_init(elev=27, azim=-55)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor(bg)
            axis.pane.set_edgecolor(grid)
            axis._axinfo["grid"]["color"] = grid
    if title is not None:
        fig.suptitle(str(title), color=ink)
    if filename is not None:
        path = Path(filename).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=180, facecolor=bg)
    if show:
        plt.show()
    return fig


def _validity(a):
    h = (a + a.conj().T) / 2
    tr = np.trace(a)
    herm = float(np.linalg.norm(a - a.conj().T))
    eig = np.linalg.eigvalsh(h)
    valid = bool(abs(tr - 1) <= 1e-8 and herm <= 1e-8 and eig[0] >= -1e-8)
    p = eig[eig > 0]
    return {
        "trace": float(tr.real), "trace_im": float(tr.imag),
        "trace_error": float(abs(tr - 1)), "hermiticity": herm,
        "min_eigenvalue": float(eig[0]), "valid": valid,
        "purity": float(np.trace(a @ a).real) if valid else None,
        "entropy": float(-np.sum(p * np.log2(p))) if valid else None,
        "norm": float(np.linalg.norm(a)),
    }


def _bloch(a, n):
    """Single-spin expectations in MSB-first basis; avoids constructing full Pauli operators."""
    diagonal = np.diag(a).real
    indices = np.arange(len(a))
    values = []
    for i in range(n):
        mask = 1 << (n - i - 1)
        low = indices[(indices & mask) == 0]
        high = low | mask
        coherence = np.sum(a[high, low])
        values.append([float(2 * coherence.real), float(2 * coherence.imag),
                       float(np.sum(diagonal[low] - diagonal[high]))])
    return values


def _snapshot(rho, n, epsilon):
    a = _matrix(rho)
    identity = np.eye(len(a)) / len(a)
    eff = None if epsilon is None else identity + (a - identity) / epsilon
    diagnostic = {"physical": _validity(a),
                  "effective": None if eff is None else _validity(eff)}
    return {
        "matrix": _complex(a),
        "diagnostics": diagnostic,
        "bloch": {"physical": _bloch(a, n),
                  "effective": None if eff is None else _bloch(eff, n)},
    }


def _same_time(a, b):
    return abs(float(a) - float(b)) <= 1e-12


def _find_state_time(states, t):
    if states is None:
        return None
    ids = [i for i, s in enumerate(states) if _same_time(s["time"], t)]
    return ids[0] if len(ids) == 1 else None


def _timing_match(p, h):
    return (p["operation"] == h["operation"] and
            _same_time(p["start"], h["start"]) and _same_time(p["end"], h["end"]))


def _enrich_rf(event, ss):
    """Display-only derived frequency metadata; do not modify the stored history."""
    if event.get("operation") != "rf":
        return event
    target = int(event["target"])
    if "carrier_frequency" not in event:
        event["carrier_frequency"] = float(ss.resonance_frequency(target) + event["carrier_offset"])
    event.setdefault("channel", str(ss.nucleus_species[target]))
    # Channel reference is the fixed rotating-frame carrier, not the target resonance.
    ref = float(ss.reference_frequency[target])
    event["channel_reference_frequency"] = ref
    event["carrier_reference_offset"] = float(event["carrier_frequency"] - ref)
    event["target_resonance_frequency"] = float(ss.resonance_frequency(target))
    event["phase_deg"] = float(np.degrees(event["phase"]) % 360)
    event["angle_deg"] = (None if event.get("angle") is None
                          else float(np.degrees(event["angle"])))
    # Nominal commanded nutation rate; local RF calibration errors remain in H_RF.
    event["carrier_magnitude"] = abs(event["carrier_frequency"])
    return event


def _capture_history(sim, ss, epsilon, observation_start, observation_end):
    raw = sim.history
    if not isinstance(raw, Mapping):
        raise ValueError("Expected the current dictionary-based simulator history")
    # Accept the old uppercase key for viewing only; simulator itself needs the
    # lowercase key fix before it can execute operations.
    raw = {k: raw.get(k, raw.get("HAMILTONIAN") if k == "hamiltonian" else None)
           for k in _HISTORY_KEYS}
    hist = {k: None if raw[k] is None else [] for k in raw}
    for k in ("gate", "pulse"):
        if raw[k] is not None:
            for record in raw[k]:
                item = _plain(record)
                hist[k].append(_enrich_rf(item, ss) if k == "pulse" else item)
    if raw["state"] is not None:
        for record in raw["state"]:
            item = _plain({k: v for k, v in record.items() if k != "rho"})
            item["snapshot"] = _snapshot(record["rho"], ss.n, epsilon)
            hist["state"].append(item)
    if raw["hamiltonian"] is not None:
        for record in raw["hamiltonian"]:
            item = _plain({k: v for k, v in record.items() if k not in ("first", "last")})
            for endpoint in ("first", "last"):
                item[endpoint] = {str(k): _complex(v) for k, v in record[endpoint].items()}
            hist["hamiltonian"].append(_enrich_rf(item, ss))
    gates, pulses, states, hams = (hist[k] for k in _HISTORY_KEYS)
    # Associate histories only when the real timing/operation metadata agrees.
    # Prefer the shared primitive ordering when all histories were active from reset.
    state_events = [] if states is None else states[1:]
    for series, other, other_key in ((pulses, hams, "hamiltonian_index"),
                                      (hams, pulses, "pulse_index")):
        if series is None:
            continue
        ordered = other is not None and len(series) == len(other) and all(
            _timing_match(p, h) for p, h in zip(series, other)
        )
        state_ordered = states is not None and len(series) == len(state_events) and all(
            p["operation"] == q["operation"] and _same_time(p["end"], q["time"])
            for p, q in zip(series, state_events)
        )
        for i, p in enumerate(series):
            p[other_key] = i if ordered else None
            if other is not None and not ordered:
                matches = [j for j, h in enumerate(other) if _timing_match(p, h)]
                if len(matches) == 1:
                    p[other_key] = matches[0]
            p["state_after"] = i + 1 if state_ordered else _find_state_time(states, p["end"])
            p["state_before"] = i if state_ordered else _find_state_time(states, p["start"])
            p["gate_index"] = None
            p["section"] = "preparation" if p.get("source") == "prepare" else "manual"
            if observation_start is not None and p["start"] >= observation_start - 1e-12:
                if observation_end is None or p["end"] <= observation_end + 1e-12:
                    if p["section"] != "preparation":
                        p["section"] = "observation"
    if gates is not None:
        for i, g in enumerate(gates):
            a, b = g.get("pulse_start"), g.get("pulse_end")
            linked = (pulses is not None and isinstance(a, int) and isinstance(b, int)
                      and 0 <= a <= b <= len(pulses))
            if linked and a < b:
                linked = _same_time(pulses[a]["start"], g["start"]) and _same_time(pulses[b - 1]["end"], g["end"])
            if linked and a == b:
                linked = _same_time(g["start"], g["end"])
            g["pulse_start"] = a if linked else None
            g["pulse_end"] = b if linked else None
            g["state_before"] = _find_state_time(states, g["start"])
            g["state_after"] = _find_state_time(states, g["end"])
            if linked and a < b:
                g["state_before"], g["state_after"] = pulses[a]["state_before"], pulses[b - 1]["state_after"]
                for p in pulses[a:b]:
                    p["gate_index"], p["section"] = i, "logic"
                    j = p["hamiltonian_index"]
                    if j is not None:
                        hams[j]["gate_index"], hams[j]["section"] = i, "logic"
            elif hams is not None:
                # Hamiltonian history can be active independently of pulse history.
                for h in hams:
                    if (h.get("source") != "prepare" and h["duration"] > 0 and
                            h["start"] >= g["start"] - 1e-12 and h["end"] <= g["end"] + 1e-12):
                        h["gate_index"], h["section"] = i, "logic"
    return hist


def _per_channel(value, channel, default=None):
    return value.get(channel, default) if isinstance(value, Mapping) else value


def _acquisition(result, ss, channel, ppm, carrier_offset, phase,
                 spectral_width, acquisition_rho):
    """Interpret supplied arrays without synthesizing acquisition data."""
    try:
        t, fid, f, spec = result
    except (TypeError, ValueError) as exc:
        raise ValueError("readout must contain (times, fid, frequencies, spectrum)") from exc
    t, f = np.asarray(t, dtype=float), np.asarray(f, dtype=float)
    fid, spec = np.asarray(fid, dtype=complex), np.asarray(spec, dtype=complex)
    if (t.ndim != 1 or t.shape != fid.shape or f.ndim != 1 or f.shape != spec.shape
            or not t.size or not f.size):
        raise ValueError("Invalid acquisition array shapes")
    if not all(np.isfinite(a).all() for a in (t, fid, f, spec)):
        raise ValueError("Acquisition arrays must be finite")
    fc, phase = _finite(carrier_offset, "carrier_offset"), _finite(phase, "phase")
    i = int(ss.channel_spins(channel)[0])
    f0, ref = float(ss.larmor_frequency[i]), float(ss.reference_chemical_shift[i])
    hz = (f - ref) * f0 / 1e6 - fc if ppm else f
    shift = f if ppm else spectroscopy.frequency_to_ppm(hz + fc, ss, channel)
    if len(t) > 1:
        dt = np.diff(t)
        if dt[0] <= 0 or not np.allclose(dt, dt[0], rtol=1e-6, atol=1e-15):
            raise ValueError("Acquisition times must have a positive uniform dwell")
        dwell = float(dt[0])
    elif spectral_width is not None:
        sw = _finite(spectral_width, "spectral_width")
        if sw <= 0:
            raise ValueError("spectral_width must be positive")
        dwell = 1 / (2 * sw)
    elif len(hz) > 1:
        df = np.diff(hz)
        dwell = 1 / (len(hz) * abs(float(df[0]))) if df[0] != 0 and np.allclose(df, df[0]) else None
    else:
        dwell = None
    nyquist = None if dwell is None else 1 / (2 * dwell)
    resolution = None if dwell is None else 1 / (len(t) * dwell)
    magnitude = abs(spec)
    peaks = []
    if len(magnitude) > 2 and magnitude.max() > 0 and np.max(abs(fid)) > 0:
        indices, _ = find_peaks(magnitude, prominence=.025 * magnitude.max())
        for j in sorted(indices, key=lambda k: magnitude[k], reverse=True)[:32]:
            peaks.append(dict(index=int(j), hz=float(hz[j]), ppm=float(shift[j]),
                              magnitude=float(magnitude[j]), re=float(spec[j].real),
                              im=float(spec[j].imag), phase_deg=float(np.degrees(np.angle(spec[j])))))
    # Nominal line frequencies are from the current spin-system model, not a
    # fitted spectrum. Coherences are shown only for an explicit acquisition state.
    supplied_state = acquisition_rho is not None
    source = (np.zeros((ss.dim, ss.dim), complex) if not supplied_state else
              _matrix(acquisition_rho, shape=(ss.dim, ss.dim), label="acquisition_rho"))
    nominal = spectroscopy.transitions(source, ss, channel, fc)
    nominal.sort(key=lambda x: x["hz"])
    for j, tr in enumerate(nominal):
        tr["outside"] = bool(nyquist is not None and not -nyquist <= tr["hz"] < nyquist)
        linewidth = 0 if ss.evolution_mode == "unitary" else 1 / (np.pi * ss.T2[tr["spin"]])
        tr["overlap"] = bool(any(
            abs(tr["hz"] - nominal[k]["hz"]) < max(1e-8, resolution or 0, linewidth)
            for k in (j - 1, j + 1) if 0 <= k < len(nominal)))
        if not supplied_state:
            tr["re"] = tr["im"] = None
    return {
        "channel": str(channel), "t": t.tolist(), "fid": _complex(fid),
        "hz": hz.tolist(), "ppm": shift.tolist(), "spectrum": _complex(spec),
        "peaks": peaks, "transitions": nominal, "coherences_supplied": supplied_state,
        "dwell": dwell, "nyquist": nyquist, "resolution": resolution,
        "carrier_offset": fc, "phase": phase, "axis_is_ppm": bool(ppm),
        "alias_warning": any(p["outside"] for p in nominal),
    }


def _readouts(readout, ss, *, channel, ppm, carrier_offset, phase,
              spectral_width, acquisition_rho):
    if readout is None:
        return []
    if isinstance(readout, Mapping):
        pairs = list(readout.items())
    else:
        if channel is None:
            if len(ss.channels) != 1:
                raise ValueError("Specify channel for a single readout in a multichannel system")
            channel = ss.channels[0]
        pairs = [(channel, readout)]
    result = []
    for ch, value in pairs:
        if ch not in ss.channels:
            raise ValueError(f"Unknown readout channel: {ch!r}")
        if channel is not None and ch != channel and isinstance(readout, Mapping):
            continue
        result.append(_acquisition(value, ss, ch, _per_channel(ppm, ch, False),
                                   _per_channel(carrier_offset, ch, 0),
                                   _per_channel(phase, ch, 0),
                                   _per_channel(spectral_width, ch),
                                   _per_channel(acquisition_rho, ch)))
    if channel is not None and not result:
        raise ValueError(f"No supplied readout for channel {channel!r}")
    return result


def _capture(sim, readout=None, *, rho=None, tomography_result=None,
             acquisition_rho=None, reference_time=None, observation_start=None,
             observation_end=None, channel=None, ppm=False, carrier_offset=0,
             phase=0, spectral_width=None):
    ss = sim.spin_system
    eps = _epsilon(sim)
    elapsed = _finite(sim.time, "simulation time")
    shape = (ss.dim, ss.dim)
    final = _matrix(sim.rho, shape=shape, label="sim.rho")
    reference = None if rho is None else _matrix(rho, shape=shape, label="rho")
    recon = (None if tomography_result is None else
             _matrix(tomography_result, shape=shape, label="tomography_result"))
    if reference_time is not None and reference is None:
        raise ValueError("reference_time requires an explicitly supplied rho")
    for name, value in (("reference_time", reference_time),
                        ("observation_start", observation_start),
                        ("observation_end", observation_end)):
        if value is not None and not 0 <= _finite(value, name) <= elapsed + 1e-12:
            raise ValueError(f"{name} must fall within the simulation timeline")
    if observation_end is not None and (observation_start is None or observation_end < observation_start):
        raise ValueError("observation_end requires a preceding observation_start")
    history = _capture_history(sim, ss, eps, observation_start, observation_end)
    terms = {
        "H_lab": hamiltonian.laboratory(ss),
        "H_zeeman": hamiltonian.zeeman(ss),
        "H_cs": hamiltonian.chemical_shift(ss),
        "H_J": hamiltonian.coupling(ss),
        "H_inhomogeneity": hamiltonian.field_inhomogeneity(ss),
        "H_internal": hamiltonian.internal(ss),
    }
    return {
        "schema": 1, "epsilon": eps, "elapsed": elapsed,
        "reference_time": reference_time, "observation_start": observation_start,
        "observation_end": observation_end,
        "history": history,
        "final": _snapshot(final, ss.n, eps),
        "reference": None if reference is None else _snapshot(reference, ss.n, eps),
        "tomography": None if recon is None else _snapshot(recon, ss.n, eps),
        "readouts": _readouts(readout, ss, channel=channel, ppm=ppm,
                              carrier_offset=carrier_offset, phase=phase,
                              spectral_width=spectral_width, acquisition_rho=acquisition_rho),
        "static": {k: _complex(v) for k, v in terms.items()},
        "energy_levels_hz": (np.linalg.eigvalsh(terms["H_internal"]) / (2 * np.pi)).tolist(),
        "system": {
            "n": int(ss.n), "dim": int(ss.dim), "B0": float(ss.B0),
            "T": float(ss.temperature), "mode": str(ss.evolution_mode),
            "channels": list(map(str, ss.channels)), "spatial": len(sim.positions),
            "field_inhomogeneity": float(sim.field_inhomogeneity),
            "rf_inhomogeneity": float(sim.rf_inhomogeneity),
            "receiver_noise": float(sim.receiver_noise),
            "gradient_strength": float(sim.gradient_strength),
            "gradient_duration": float(sim.gradient_duration),
            "spins": [{
                "species": str(ss.nucleus_species[i]), "shift": float(ss.chemical_shifts[i]),
                "gamma": float(ss.gamma[i]), "T1": float(ss.T1[i]), "T2": float(ss.T2[i]),
                "resonance": float(ss.resonance_frequency(i)),
                "reference": float(ss.reference_frequency[i]),
                "offset": float(ss.offset(i) / (2 * np.pi)),
                "gate_amplitude": float(sim.gate_amplitude[i]),
                "rf_amplitude_error": float(ss.rf_amplitude_error[str(ss.nucleus_species[i])]),
                "rf_phase_error": float(ss.rf_phase_error[str(ss.nucleus_species[i])]),
            } for i in range(ss.n)],
            "couplings": [{"i": int(i), "j": int(j), "hz": float(v)}
                          for (i, j), v in ss.couplings.items()],
        },
    }


def dashboard(sim, readout=None, *, rho=None, tomography_result=None,
              acquisition_rho=None, reference_time=None,
              observation_start=None, observation_end=None,
              channel=None, ppm=False, carrier_offset=0, phase=0,
              spectral_width=None, filename="nmr_workbench.html",
              open_browser=True, theme="dark"):
    """Generate a standalone, offline HTML workbench using current results.

    readout: sim.readout(...) result (tuple for one channel or dict of tuples).
    rho: optional saved physical density matrix (e.g. before observation).
        If provided, this is the explicit comparison reference for tomography.
        Otherwise the current final state is shown; no residual is attributed
        to tomography without a supplied reference.
    tomography_result: previously acquired physical reconstructed density matrix.
    acquisition_rho: optional state copied immediately before readout; used
        solely for nominal transition coherences, not to fabricate signals.
    reference_time / observation_start / observation_end: optional physical
        timeline markers captured by the caller. Observation is not inferred
        from anonymous RF/gradient events. If only observation_start is set,
        the range is labeled 'After observation marker'.
    ppm, carrier_offset, phase, spectral_width: metadata matching readout().
        Values may be scalar or per-channel mappings; phase is in radians.
        The browser can apply additional phase correction without altering
        the passed spectrum.
    """
    if theme not in ("dark", "light"):
        raise ValueError("theme must be 'dark' or 'light'")
    data = _capture(sim, readout, rho=rho, tomography_result=tomography_result,
                    acquisition_rho=acquisition_rho, reference_time=reference_time,
                    observation_start=observation_start, observation_end=observation_end,
                    channel=channel, ppm=ppm, carrier_offset=carrier_offset,
                    phase=phase, spectral_width=spectral_width)
    data["theme"] = theme
    payload = json.dumps(data, default=_plain, allow_nan=False, ensure_ascii=False,
                         separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_name("workbench.html").read_text(encoding="utf-8")
    marker = "__NMR_PAYLOAD__"
    if template.count(marker) != 1:
        raise ValueError("workbench.html must be the matching unrendered template")
    path = Path(filename).expanduser().resolve()
    if path == Path(__file__).with_name("workbench.html").resolve():
        raise ValueError("Do not overwrite the workbench.html template")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template.replace(marker, payload, 1), encoding="utf-8")
    if open_browser:
        webbrowser.open(path.as_uri())
    return path
