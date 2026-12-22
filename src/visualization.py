"""Offline NMR-QIP visualization.

Reads the current Simulator and supplied results. The Python dashboard exporter
can optionally acquire each channel on an independent simulator copy. The offline
HTML viewer itself never runs physical evolution, preparation or tomography.
Place this file and workbench.html next to simulator.py in the src package.
"""
from __future__ import annotations

import json
from pathlib import Path
import webbrowser
from collections.abc import Mapping
from copy import deepcopy

import numpy as np
from scipy.signal import find_peaks

from . import hamiltonian, spectroscopy, operators, state, gates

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


def plotmatrix(matin, *, title=None, theme=None, limit=None, filename=None,
               show=True):
    """Real and imaginary signed 3-D bar plots, adapted from qip_helper.plotmatrix.

    Row and column axes follow the actual matrix indices. Both plots have the
    same symmetric zero-centered z limits. Returns the Matplotlib Figure; the
    caller may display, save or close it. Matplotlib is imported lazily.
    """
    import matplotlib.pyplot as plt

    a = _matrix(matin)
    theme = _resolve_theme(theme)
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
    fig = plt.figure(figsize=(11, 5.4), facecolor=bg)
    # Explicit 3D layout avoids unreliable constrained-layout estimates for
    # projected labels and scientific-notation tick marks.
    fig.subplots_adjust(left=.035, right=.965, bottom=.09, top=.86 if title else .93, wspace=.10)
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
    processed = getattr(result, "processed_fid", None)
    lb = getattr(result, "line_broadening", None)
    if processed is not None:
        processed = np.asarray(processed, dtype=complex)
        if processed.shape != fid.shape or not np.isfinite(processed).all():
            raise ValueError("Invalid processed FID")
    if lb is not None:
        lb = _finite(lb, "line_broadening")
        if lb < 0:
            raise ValueError("line_broadening must be nonnegative")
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
        linewidth = (0 if ss.evolution_mode == "unitary" else 1 / (np.pi * ss.T2[tr["spin"]])) + (lb or 0)
        tr["overlap"] = bool(any(
            abs(tr["hz"] - nominal[k]["hz"]) < max(1e-8, resolution or 0, linewidth)
            for k in (j - 1, j + 1) if 0 <= k < len(nominal)))
        if not supplied_state:
            tr["re"] = tr["im"] = None
    return {
        "channel": str(channel), "t": t.tolist(), "fid": _complex(fid),
        "processed_fid": None if processed is None else _complex(processed), "line_broadening": lb,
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


def _dashboard_acquire(sim, channel, spectral_width, time_domain_points, zero_fill, phase, carrier_offset, ppm, line_broadening, observe, observation_amplitude):
    """Perform the normal channel-specific experiment on independent copies."""
    ss = sim.spin_system
    channels = list(ss.channels) if channel is None else [channel]
    if any(ch not in ss.channels for ch in channels):
        raise ValueError("Unknown readout channel")

    # Copy the RNG too: use independent, reproducible receiver streams without
    # advancing the caller's RNG or accidentally repeating the same noise.
    seed_source = deepcopy(sim.rng)
    acquisitions, states, branches = {}, {}, []
    base_history = _capture_history(sim, ss, _epsilon(sim), None, None)
    for ch in channels:
        sw = _per_channel(spectral_width, ch)
        td = _per_channel(time_domain_points, ch)
        if sw is None or td is None:
            raise ValueError(f"Missing spectral_width or time_domain_points for {ch}")
        zf = _per_channel(zero_fill, ch, 2)
        ph = _per_channel(phase, ch, 0)
        fc = _per_channel(carrier_offset, ch, 0)
        use_ppm = _per_channel(ppm, ch, False)
        lb = _per_channel(line_broadening, ch, 0.0)
        amp = _per_channel(observation_amplitude, ch, gates.HARD_AMPLITUDE)
        if observe and (not np.isfinite(amp) or amp <= 0):
            raise ValueError("Observation amplitude must be finite and positive")

        experiment = deepcopy(sim)
        if experiment.receiver_noise > 0:
            experiment.rng = np.random.default_rng(int(seed_source.integers(0, 2**63-1)))
        start = experiment.time
        if observe:
            experiment.observation_block(channel=ch, amplitude=amp)
        end = experiment.time
        states[ch] = experiment.rho.copy()
        acquisitions[ch] = experiment.readout(sw, td, zero_fill=zf, phase=ph, carrier_offset=fc, ppm=use_ppm, channel=ch, line_broadening=lb)

        history = _capture_history(experiment, experiment.spin_system, _epsilon(experiment), start if observe else None, end if observe else None)
        if observe:
            # Identify appended observation events by record boundaries, not
            # ambiguous equal timestamps from zero-duration operations.
            for key in ("pulse", "hamiltonian"):
                if history[key] is not None:
                    prefix_count = len(base_history[key])
                    for old, recorded in zip(base_history[key], history[key][:prefix_count]):
                        recorded["section"] = old["section"]
                    for recorded in history[key][prefix_count:]:
                        recorded["section"] = "observation"
                        recorded["gate_index"] = None
        # Share common history with the main timeline instead of exporting the
        # full circuit once per channel. Fall back to a complete category if
        # association metadata changed (e.g. a zero-duration event).
        tails = {}
        for key, records in history.items():
            base = base_history[key]
            if records is None:
                tails[key] = None
            elif base is not None and records[:len(base)] == base:
                tails[key] = {"prefix": len(base), "records": records[len(base):]}
            else:
                tails[key] = {"prefix": 0, "records": records}
        branches.append({"channel": str(ch), "start": float(start), "end": float(end), "observed": bool(observe), "observation_amplitude": float(amp) if observe else None, "final": _snapshot(states[ch], ss.n, _epsilon(sim)), "history": tails})

    return acquisitions, states, branches


def dashboard(sim, readout=None, *, rho=None, tomography_result=None, acquisition_rho=None, reference_time=None, observation_start=None, observation_end=None, channel=None, ppm=False, carrier_offset=0, phase=0, spectral_width=None, time_domain_points=None, zero_fill=2, line_broadening=0.0, observe=True, observation_amplitude=gates.HARD_AMPLITUDE, pre_broadening=False, post_broadening=True, filename="nmr_workbench.html", open_browser=True, theme="dark"):
    """Generate an offline HTML workbench.

    Automatic acquisition: provide spectral_width and time_domain_points.
    Each selected channel gets its own deepcopy(sim), observation_block(channel=ch)
    (unless observe=False), then readout() with the supplied parameters.
    All readout parameters and observation_amplitude may be scalar or channel
    mappings. Channel copies have independent reproducible receiver RNGs; the
    caller's state, clock, history and RNG are not modified. The original circuit
    is the main timeline, with separate observation branches. Line broadening
    is performed by readout(), never by the HTML viewer.

    Example:
        dashboard(sim, spectral_width=150, time_domain_points={"H1": 5120, "C13": 512}, zero_fill={"H1": 2, "C13": 4}, line_broadening={"H1": 0.2, "C13": 0.5}, pre_broadening=True, post_broadening=True)

    Explicit acquisition: pass readout= from sim.readout(), optionally with
    channel-specific acquisition_rho and axis metadata. No new physics is
    executed in this mode. Legacy four-item tuples have raw FIDs only.
    With neither acquisition parameter nor readout, export existing state/history
    only. Tomography remains explicitly supplied, not automatically performed.
    For automatic acquisition, the current pre-observation density matrix is
    the default comparison reference; pass rho/reference_time for an earlier one.
    """
    if not all(isinstance(v, (bool, np.bool_)) for v in (observe, pre_broadening, post_broadening)):
        raise ValueError("observe and broadening display flags must be Boolean")
    if theme not in ("dark", "light"):
        raise ValueError("theme must be 'dark' or 'light'")
    branches = []
    if readout is not None and time_domain_points is not None:
        raise ValueError("Supply precomputed readout or automatic acquisition parameters, not both")
    if readout is None and (spectral_width is not None or time_domain_points is not None):
        if spectral_width is None or time_domain_points is None:
            raise ValueError("Automatic acquisition requires spectral_width and time_domain_points")
        if acquisition_rho is not None or observation_start is not None or observation_end is not None:
            raise ValueError("Automatic acquisition records its own channel-specific observation states and times")
        if rho is None:
            if reference_time is not None and not _same_time(reference_time, sim.time):
                raise ValueError("An earlier reference_time requires the corresponding saved rho")
            rho = sim.rho.copy()
            reference_time = sim.time if reference_time is None else reference_time
        readout, acquisition_rho, branches = _dashboard_acquire(sim, channel, spectral_width, time_domain_points, zero_fill, phase, carrier_offset, ppm, line_broadening, observe, observation_amplitude)
    data = _capture(sim, readout, rho=rho, tomography_result=tomography_result,
                    acquisition_rho=acquisition_rho, reference_time=reference_time,
                    observation_start=observation_start, observation_end=observation_end,
                    channel=channel, ppm=ppm, carrier_offset=carrier_offset,
                    phase=phase, spectral_width=spectral_width)
    data["theme"] = theme
    data["branches"] = branches
    data["pre_broadening"] = bool(pre_broadening)
    data["post_broadening"] = bool(post_broadening)
    for result in data["readouts"]:
        matrix = _per_channel(acquisition_rho, result["channel"])
        if matrix is not None:
            result["acquisition_state"] = _snapshot(_matrix(matrix, shape=(sim.spin_system.dim, sim.spin_system.dim)), sim.spin_system.n, _epsilon(sim))
        else:
            result["acquisition_state"] = None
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


# Standalone plotting and analysis API. None of these functions evolves a state.
_THEME = "light"


def _resolve_theme(theme):
    theme = _THEME if theme is None else theme
    if theme not in ("light", "dark"):
        raise ValueError("theme must be 'light' or 'dark'")
    return theme


def set_theme(theme):
    """Set the default theme for standalone plots; dashboard retains its own theme."""
    global _THEME
    _THEME = _resolve_theme(theme)


def _style(theme):
    dark = _resolve_theme(theme) == "dark"
    return {
        "bg": "#333333" if dark else "#ffffff",
        "ink": "#e3e3e3" if dark else "#263340",
        "grid": "#575757" if dark else "#dce2e7",
        "colors": (["#74b5e9", "#e8a26c", "#bca0ee", "#66c9ba", "#dc8cba", "#e4be69"]
                   if dark else ["#2463a7", "#ae542b", "#7954a1", "#238b79", "#aa477d", "#a77b18"]),
        "negative": "#ce856d" if dark else "#be6954",
    }


def _axes(rows=1, cols=1, *, theme=None, figsize=None):
    import matplotlib.pyplot as plt
    style = _style(theme)
    fig, axes = plt.subplots(rows, cols, squeeze=False, layout="constrained",
                             figsize=figsize or (5.7 * cols, 3.5 * rows),
                             facecolor=style["bg"])
    for ax in axes.flat:
        _decorate(ax, style)
    return fig, axes, style


def _decorate(ax, style, grid=True):
    ax.set_facecolor(style["bg"])
    ax.tick_params(colors=style["ink"], labelsize=9)
    ax.xaxis.label.set_color(style["ink"])
    ax.yaxis.label.set_color(style["ink"])
    ax.title.set_color(style["ink"])
    ax.xaxis.get_offset_text().set_color(style["ink"])
    ax.yaxis.get_offset_text().set_color(style["ink"])
    for spine in ax.spines.values():
        spine.set_color(style["grid"])
    ax.set_axisbelow(True)
    ax.grid(grid, color=style["grid"], alpha=.45, linewidth=.7) if grid else ax.grid(False)


def _legend(ax, style, **kwargs):
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(facecolor=style["bg"], edgecolor=style["grid"],
                  labelcolor=style["ink"], fontsize=8, **kwargs)


def _finish(fig, style, filename=None, show=True, title=None):
    import matplotlib.pyplot as plt
    if title:
        fig.suptitle(title, color=style["ink"])
    if filename is not None:
        path = Path(filename).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=180, facecolor=fig.get_facecolor())
    if show:
        plt.show()
    return fig


def _is_sim(value):
    return hasattr(value, "spin_system") and hasattr(value, "rhos")


def _ss(value):
    return value.spin_system if hasattr(value, "spin_system") else value


def _state_array(value, effective=None, epsilon=None):
    """Return (matrix, state label); never clip or project effective states."""
    sim = _is_sim(value)
    a = _matrix(value.rho if sim else value)
    eps = (_epsilon(value) if sim else None) if epsilon is None else _finite(epsilon, "epsilon")
    if effective is None:
        effective = eps is not None
    if effective:
        if eps is None or abs(eps) < 1e-15:
            raise ValueError("Effective state requires a nonzero PPS reference polarization (epsilon)")
        a = state.effective_state(a, eps)
    return a, "Effective" if effective else "Physical"


def _qubits(a):
    d = len(a)
    if d < 2 or d & (d - 1):
        raise ValueError("Expected a spin-1/2 density matrix of dimension 2**n")
    return d.bit_length() - 1


def _indices(items, size, label):
    if items is None:
        return list(range(size))
    values = [items] if isinstance(items, (int, np.integer)) else list(items)
    if not values or any(not isinstance(i, (int, np.integer)) or i < 0 or i >= size for i in values):
        raise ValueError(f"Invalid {label}; expected indices in [0, {size - 1}]")
    return [int(i) for i in values]


def _heat(ax, fig, a, style, title, *, limit=None, cmap="RdBu_r", signed=True,
          vmin=None, vmax=None, basis=True):
    a = np.ma.asarray(a)
    if signed:
        m = max(float(np.max(np.abs(a))) if a.count() else 0, 1e-15) if limit is None else limit
        vmin, vmax = -m, m
    c = ax.imshow(a, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest", aspect="auto")
    ax.set_title(title)
    ax.grid(False)
    d = a.shape[0]
    ticks = np.unique(np.linspace(0, d - 1, min(12, d), dtype=int))
    labels = _basis_labels(d) if basis else [str(i) for i in range(d)]
    ax.set_xticks(ticks, [labels[i] for i in ticks], rotation=45, ha="right")
    ax.set_yticks(ticks, [labels[i] for i in ticks])
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    bar = fig.colorbar(c, ax=ax, fraction=.046, pad=.04)
    bar.ax.tick_params(colors=style["ink"], labelsize=8)
    return c


def _matrix_grid(matrices, titles, *, theme=None, filename=None, show=True,
                 title=None, shared=True):
    arrays = [_matrix(a) for a in matrices]
    bound = max(1e-15, max(max(np.abs(a.real).max(), np.abs(a.imag).max()) for a in arrays))
    fig, axes, style = _axes(len(arrays), 2, theme=theme, figsize=(10, 3.7 * len(arrays)))
    for row, (a, name) in enumerate(zip(arrays, titles)):
        lim = bound if shared else max(1e-15, np.abs(a.real).max(), np.abs(a.imag).max())
        _heat(axes[row, 0], fig, a.real, style, name + " · Real", limit=lim)
        _heat(axes[row, 1], fig, a.imag, style, name + " · Imaginary", limit=lim)
    return _finish(fig, style, filename, show, title)


# State inspection -----------------------------------------------------------

def plot_state(sim, *, effective=None, theme=None, filename=None, show=True):
    """Plot the current state; auto-select effective state only when epsilon exists."""
    a, label = _state_array(sim, effective)
    return plotmatrix(a, title=label + " density matrix", theme=theme,
                      filename=filename, show=show)


def plot_heatmap(rho, *, title=None, theme=None, filename=None, show=True):
    """Signed real and imaginary matrix heatmaps using a shared color scale."""
    return _matrix_grid([rho], ["Matrix"], theme=theme, filename=filename, show=show, title=title)


def plot_probabilities(sim, *, effective=None, epsilon=None, theme=None, filename=None, show=True):
    """Plot diagonal entries; negative reconstructed populations are not clipped."""
    a, label = _state_array(sim, effective, epsilon)
    values = np.diag(a).real
    fig, axes, style = _axes(theme=theme)
    ax = axes[0, 0]
    ax.bar(np.arange(len(a)), values, color=[style["negative"] if v < 0 else style["colors"][0] for v in values])
    ax.set_xticks(np.arange(len(a)), _basis_labels(len(a)), rotation=45, ha="right")
    ax.set(xlabel="Basis state", ylabel="Population", title=label + " computational-basis diagonal")
    ax.axhline(0, color=style["ink"], lw=.7)
    return _finish(fig, style, filename, show)


def plot_bloch(sim, *, spins=None, effective=None, epsilon=None, theme=None, filename=None, show=True):
    """Single-spin reduced Bloch vectors; nonphysical vectors are shown unmodified."""
    import matplotlib.pyplot as plt
    a, label = _state_array(sim, effective, epsilon)
    n = _qubits(a)
    indices = _indices(spins, n, "spin")
    vectors = _bloch(a, n)
    style = _style(theme)
    cols = min(3, len(indices))
    rows = (len(indices) + cols - 1) // cols
    fig = plt.figure(figsize=(3.9 * cols, 3.8 * rows), facecolor=style["bg"], layout="constrained")
    u = np.linspace(0, 2 * np.pi, 25)
    v = np.linspace(0, np.pi, 13)
    x, y, z = np.outer(np.cos(u), np.sin(v)), np.outer(np.sin(u), np.sin(v)), np.outer(np.ones_like(u), np.cos(v))
    for j, i in enumerate(indices, 1):
        ax = fig.add_subplot(rows, cols, j, projection="3d", facecolor=style["bg"])
        r = np.asarray(vectors[i])
        lim = max(1.13, 1.13 * np.max(abs(r)))
        ax.plot_wireframe(x, y, z, color=style["grid"], linewidth=.55, alpha=.75)
        for k in range(3):
            axis = np.zeros(3)
            axis[k] = 1
            ax.plot(*np.stack([-axis, axis]).T, color=style["ink"], lw=.7)
        ax.quiver(0, 0, 0, *r, color=style["colors"][(j - 1) % len(style["colors"])], linewidth=2.2)
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), zlim=(-lim, lim),
               xlabel="X", ylabel="Y", zlabel="Z")
        name = f"q{i}" if not _is_sim(sim) else f"q{i} · {sim.spin_system.nucleus_species[i]}"
        ax.set_title(name + f"\n({r[0]:.3g}, {r[1]:.3g}, {r[2]:.3g})", color=style["ink"])
        ax.tick_params(colors=style["ink"], labelsize=7)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.label.set_color(style["ink"])
            axis.pane.set_facecolor(style["bg"])
            axis.pane.set_edgecolor(style["grid"])
        ax.set_box_aspect((1, 1, 1))
    note = " · nonphysical state (not projected)" if not _validity(a)["valid"] else ""
    return _finish(fig, style, filename, show, label + " Bloch vectors" + note)


def _pauli(label, n):
    if not isinstance(label, str) or len(label) != n or set(label) - set("IXYZ"):
        raise ValueError(f"Expected a length-{n} Pauli string using I, X, Y, Z")
    mats = {"I": np.eye(2), "X": operators.X, "Y": operators.Y, "Z": operators.Z}
    result = np.array([[1]], complex)
    for char in label:
        result = np.kron(result, mats[char])
    return result


def plot_pauli_expectations(sim, *, labels=None, effective=None, epsilon=None,
                            theme=None, filename=None, show=True):
    """Plot selected Pauli products, or all nonidentity products when omitted."""
    from itertools import product
    a, label = _state_array(sim, effective, epsilon)
    n = _qubits(a)
    labels = (["".join(p) for p in product("IXYZ", repeat=n) if any(c != "I" for c in p)]
              if labels is None else [labels] if isinstance(labels, str) else list(labels))
    if not labels:
        raise ValueError("Supply at least one Pauli string")
    values = np.array([np.trace(a @ _pauli(p, n)) for p in labels])
    fig, axes, style = _axes(theme=theme, figsize=(max(6, min(18, .42 * len(labels))), 4))
    ax = axes[0, 0]
    ax.bar(np.arange(len(labels)), values.real, color=style["colors"][0], label="Real")
    if np.max(abs(values.imag)) > 1e-12:
        ax.scatter(np.arange(len(labels)), values.imag, color=style["colors"][1], label="Imaginary")
        _legend(ax, style)
    ax.set_xticks(np.arange(len(labels)), labels, rotation=90)
    ax.set(ylabel="Expectation", title=label + " Pauli expectations")
    return _finish(fig, style, filename, show)


def plot_coherences(rho, *, theme=None, filename=None, show=True):
    """Off-diagonal magnitudes and phases (zero-magnitude phases are masked)."""
    a = _matrix(rho).copy()
    np.fill_diagonal(a, 0)
    magnitude = abs(a)
    phase = np.ma.masked_where(magnitude <= max(1e-15, magnitude.max() * 1e-12), np.angle(a, deg=True))
    fig, axes, style = _axes(1, 2, theme=theme)
    _heat(axes[0, 0], fig, magnitude, style, "Coherence magnitude", signed=False, cmap="viridis", vmin=0)
    _heat(axes[0, 1], fig, phase, style, "Coherence phase (degrees)", signed=False, cmap="twilight", vmin=-180, vmax=180)
    return _finish(fig, style, filename, show)


def compare_states(rho1, rho2, *, labels=("State A", "State B"), theme=None, filename=None, show=True):
    a = _matrix(rho1)
    b = _matrix(rho2, shape=a.shape)
    return _matrix_grid([a, b, b - a], [*labels, "B − A"], theme=theme, filename=filename, show=show)


def state_diagnostics(rho, *, effective=None, epsilon=None):
    """Return numeric diagnostics, including raw eigenvalues and physicality."""
    a, label = _state_array(rho, effective, epsilon)
    result = _validity(a)
    result.update(state=label.lower(), eigenvalues=np.linalg.eigvalsh((a + a.conj().T) / 2),
                  trace_complex=np.trace(a), purity_raw=float(np.sum(abs(a)**2)))
    return result


# Spectroscopy ---------------------------------------------------------------

def _readout_items(readout, channel=None):
    pairs = list(readout.items()) if isinstance(readout, Mapping) else [(channel or "Readout", readout)]
    if isinstance(readout, Mapping) and channel is not None:
        pairs = [(ch, value) for ch, value in pairs if ch == channel]
    if not pairs:
        raise ValueError("No matching readout supplied")
    for ch, result in pairs:
        try:
            t, fid, f, spec = (np.asarray(v) for v in result)
        except (TypeError, ValueError) as exc:
            raise ValueError("Expected (times, fid, frequencies, spectrum)") from exc
        if t.ndim != 1 or f.ndim != 1 or t.shape != fid.shape or f.shape != spec.shape or not t.size or not f.size:
            raise ValueError(f"Invalid readout shape for {ch}")
        if not all(np.isfinite(v).all() for v in (t, fid, f, spec)):
            raise ValueError("Readout contains nonfinite values")
        if np.iscomplexobj(t) or np.iscomplexobj(f):
            raise ValueError("Time and frequency axes must be real")
        yield str(ch), (t, fid, f, spec)


def _parts(y, component, imaginary):
    mode = ("both" if imaginary else "real") if component is None else component
    if mode == "both":
        return [(y.real, "Real", "-"), (y.imag, "Imaginary", "--")]
    if mode == "real":
        return [(y.real, "Real", "-")]
    if mode == "imaginary":
        return [(y.imag, "Imaginary", "-")]
    if mode == "magnitude":
        return [(abs(y), "Magnitude", "-")]
    raise ValueError("component must be 'both', 'real', 'imaginary' or 'magnitude'")


def _frequency_axis(ax, f, ppm):
    ax.set_xlabel("Chemical shift (ppm)" if ppm else "Frequency offset (Hz)")
    if ppm and len(f) > 1:
        ax.set_xlim(max(f), min(f))


def plot_readout(readout, *, view="both", channel=None, ppm=False, imaginary=True, component=None, pre_broadening=False, post_broadening=True, theme=None, filename=None, show=True):
    if view not in ("both", "fid", "spectrum"):
        raise ValueError("Invalid view")

    pairs = list(_readout_items(readout, channel))
    original = {str(key): value for key, value in readout.items()} if isinstance(readout, Mapping) else {str(channel or "Readout"): readout}
    if view != "spectrum" and post_broadening and any(not hasattr(original[ch], "processed_fid") for ch, _ in pairs):
        raise ValueError("Processed FID unavailable; pass ReadoutResult or select pre_broadening=True, post_broadening=False")

    cols = (
        int(pre_broadening and view != "spectrum")
        + int(post_broadening and view != "spectrum")
        + int(view != "fid")
    )

    if cols == 0:
        raise ValueError("No plots selected")

    fig, axes, style = _axes(len(pairs), cols, theme=theme)

    for row, (ch, (t, fid, f, spec)) in enumerate(pairs):
        entries = []

        if view != "spectrum":
            if pre_broadening:
                entries.append((t * 1000, fid, "Raw FID", False))

            if post_broadening:
                result = original[ch]

                entries.append((
                    t * 1000,
                    result.processed_fid,
                    f"Processed FID — LB = {result.line_broadening:g} Hz",
                    False
                ))

        if view != "fid":
            entries.append((f, spec, "Spectrum", True))

        for col, (x, y, name, is_spectrum) in enumerate(entries):
            ax = axes[row, col]

            for v, label, ls in _parts(y, component, imaginary):
                ax.plot(
                    x, v,
                    color=(
                        style["ink"] if ls == "--"
                        else style["colors"][row % len(style["colors"])]
                    ),
                    lw=0.9 if ls == "--" else 1.15,
                    ls=ls,
                    alpha=0.65 if ls == "--" else 1,
                    label=label
                )

            ax.set(title=f"{ch} — {name}", ylabel="Signal")

            if is_spectrum:
                _frequency_axis(ax, x, _per_channel(ppm, ch, False))
            else:
                ax.set_xlabel("Time (ms)")

            ax.axhline(0, color=style["grid"], lw=0.8)
            _legend(ax, style)

    return _finish(fig, style, filename, show)


def plot_fid(readout, **kwargs):
    return plot_readout(readout, view="fid", **kwargs)


def plot_spectrum(readout, **kwargs):
    return plot_readout(readout, view="spectrum", **kwargs)


def plot_fid_envelope(readout, **kwargs):
    """Plot |FID|, including real beat modulation; no exponential fit is implied."""
    return plot_readout(readout, view="fid", component="magnitude", **kwargs)


def plot_spectrum_phase(readout, *, channel=None, ppm=False, threshold=.01, unwrap=False,
                        theme=None, filename=None, show=True):
    """Plot phase in degrees, masking bins below a fraction of peak magnitude."""
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between zero and one")
    pairs = list(_readout_items(readout, channel))
    fig, axes, style = _axes(len(pairs), 1, theme=theme)
    for row, (ch, (_, _, f, spec)) in enumerate(pairs):
        ax = axes[row, 0]
        mask = (abs(spec) > 0) & (abs(spec) >= threshold * np.max(abs(spec)))
        phase = np.full(len(spec), np.nan)
        # Unwrap each contiguous valid band, never across masked gaps.
        starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
        ends = np.flatnonzero(mask & ~np.r_[mask[1:], False]) + 1
        for a, b in zip(starts, ends):
            p = np.angle(spec[a:b])
            phase[a:b] = np.degrees(np.unwrap(p) if unwrap else p)
        ax.plot(f, phase, ".-", lw=.8, ms=2, color=style["colors"][row % len(style["colors"])])
        ax.set(title=ch + " · Spectral phase", ylabel="Phase (degrees)")
        _frequency_axis(ax, f, _per_channel(ppm, ch, False))
    return _finish(fig, style, filename, show)


def compare_spectra(data1, data2, *, labels=("Experiment A", "Experiment B"),
                     channel=None, ppm=False, component="real", theme=None, filename=None, show=True):
    """Overlay matching channels on their supplied frequency grids, without interpolation."""
    left = dict(_readout_items(data1, channel))
    right = dict(_readout_items(data2, channel))
    if left.keys() != right.keys():
        raise ValueError("Readout channel sets must match")
    fig, axes, style = _axes(len(left), 1, theme=theme)
    for row, ch in enumerate(left):
        ax = axes[row, 0]
        for j, data in enumerate((left[ch], right[ch])):
            for y, part, ls in _parts(data[3], component, False):
                ax.plot(data[2], y, color=style["colors"][j], lw=1, ls=ls, label=f"{labels[j]} · {part}")
        ax.set(title=ch + " · Spectrum comparison", ylabel="Signal")
        _frequency_axis(ax, np.concatenate([left[ch][2], right[ch][2]]), _per_channel(ppm, ch, False))
        _legend(ax, style)
    return _finish(fig, style, filename, show)


def spectral_peaks(data, *, channel=None, prominence=.025, max_peaks=None, ppm=False):
    """Return per-channel peak candidate lists using magnitude prominence, not a fit."""
    if prominence < 0 or (max_peaks is not None and max_peaks < 0):
        raise ValueError("prominence and max_peaks must be nonnegative")
    results = {}
    for ch, (_, _, f, spec) in _readout_items(data, channel):
        m = abs(spec)
        ids, _ = find_peaks(m, prominence=prominence * m.max()) if m.max() else ([], {})
        ids = sorted(ids, key=lambda i: m[i], reverse=True)
        if max_peaks is not None:
            ids = ids[:max_peaks]
        key = "ppm" if _per_channel(ppm, ch, False) else "hz"
        results[ch] = [dict(index=int(i), **{key: float(f[i])}, magnitude=float(m[i]),
                            real=float(spec[i].real), imaginary=float(spec[i].imag),
                            phase_deg=float(np.angle(spec[i], deg=True))) for i in ids]
    return results


def acquisition_info(data, *, channel=None, ppm=False, spectral_width=None):
    """Return acquisition metadata. Width uses this simulator's half-bandwidth convention."""
    info = {}
    for ch, (t, _, f, _) in _readout_items(data, channel):
        dt = None
        if len(t) > 1:
            diff = np.diff(t)
            if diff[0] <= 0 or not np.allclose(diff, diff[0], rtol=1e-6, atol=1e-15):
                raise ValueError("Acquisition times must have uniform positive dwell")
            dt = float(diff[0])
        else:
            sw = _per_channel(spectral_width, ch)
            if sw is not None:
                sw = _finite(sw, "spectral_width")
                if sw <= 0:
                    raise ValueError("spectral_width must be positive")
                dt = 1 / (2 * sw)
            elif len(f) > 1 and not _per_channel(ppm, ch, False):
                df = np.diff(f)
                if df[0] and np.allclose(df, df[0]):
                    dt = 1 / (len(f) * abs(float(df[0])))
        info[ch] = dict(time_domain_points=len(t), fft_points=len(f), zero_fill=len(f) / len(t),
                        dwell_time=dt, acquisition_duration=None if dt is None else len(t) * dt,
                        last_sample_time=float(t[-1]), spectral_width=None if dt is None else 1/(2*dt),
                        full_bandwidth=None if dt is None else 1/dt,
                        native_resolution_hz=None if dt is None else 1/(len(t)*dt),
                        fft_spacing_hz=None if dt is None else 1/(len(f)*dt))
    return info


def _channels(ss, channel):
    channels = list(ss.channels) if channel is None else [channel]
    if any(ch not in ss.channels for ch in channels):
        raise ValueError(f"Unknown channel: {channel!r}")
    return channels


def transition_table(ss, channel=None, *, rho=None, carrier_offset=0):
    """Nominal transition list by channel; coherences are None unless rho is supplied."""
    ss = _ss(ss)
    a = np.zeros((ss.dim, ss.dim), complex) if rho is None else _matrix(rho, shape=(ss.dim, ss.dim))
    result = {}
    for ch in _channels(ss, channel):
        fc = _per_channel(carrier_offset, ch, 0)
        lines = spectroscopy.transitions(a, ss, ch, fc)
        for line in lines:
            line["ppm"] = float(spectroscopy.frequency_to_ppm(line["hz"] + fc, ss, ch))
            if rho is None:
                line["re"] = line["im"] = None
        result[str(ch)] = sorted(lines, key=lambda x: x["hz"])
    return result


def plot_transitions(ss, channel=None, *, rho=None, carrier_offset=0, ppm=False,
                     theme=None, filename=None, show=True):
    """Nominal line positions; unit stems when no acquisition state is supplied."""
    rows = transition_table(ss, channel, rho=rho, carrier_offset=carrier_offset)
    fig, axes, style = _axes(len(rows), 1, theme=theme)
    for i, (ch, lines) in enumerate(rows.items()):
        ax = axes[i, 0]
        is_ppm = _per_channel(ppm, ch, False)
        x = np.array([r["ppm" if is_ppm else "hz"] for r in lines])
        y = np.ones(len(lines)) if rho is None else np.array([abs(complex(r["re"], r["im"])) for r in lines])
        ax.vlines(x, 0, y, color=style["colors"][i % len(style["colors"])], lw=1.8)
        ax.scatter(x, y, s=12, color=style["colors"][i % len(style["colors"])])
        ax.set(title=ch + " · Nominal transitions", ylabel="Line marker" if rho is None else "Coherence magnitude")
        _frequency_axis(ax, x, is_ppm)
    return _finish(fig, style, filename, show)


def plot_transition_diagram(ss, channel=None, *, theme=None, filename=None, show=True):
    """Energy levels in the nominal internal frame and allowed single-quantum lines."""
    ss = _ss(ss)
    channels = _channels(ss, channel)
    levels = np.diag(hamiltonian.internal(ss)).real / (2 * np.pi)
    fig, axes, style = _axes(theme=theme, figsize=(max(7, min(16, 1.1*ss.dim)), 5))
    ax = axes[0, 0]
    xs = np.arange(ss.dim)
    for x, e, label in zip(xs, levels, _basis_labels(ss.dim)):
        ax.hlines(e, x-.32, x+.32, color=style["ink"], lw=2)
    for i, ch in enumerate(channels):
        c = style["colors"][i % len(style["colors"])]
        for line in transition_table(ss, ch)[str(ch)]:
            a, b = int(line["a"], 2), int(line["b"], 2)
            ax.plot([a, b], [levels[a], levels[b]], color=c, lw=.8, alpha=.6)
        ax.plot([], [], color=c, label=str(ch))
    ax.set_xticks(xs, _basis_labels(ss.dim), rotation=45)
    ax.set(xlabel="Computational basis", ylabel="Internal energy / h (Hz)", title="Allowed single-quantum transitions")
    _legend(ax, style)
    return _finish(fig, style, filename, show)


# Recorded circuit and physical events ---------------------------------------

def _history(sim, kind):
    history = getattr(sim, "history", None)
    if not isinstance(history, Mapping) or history.get(kind) is None:
        raise ValueError(f'Enable history={{"{kind}": True}} before running the simulator to use this function')
    records = history[kind]
    if not records:
        raise ValueError(f"No {kind} history events recorded yet")
    return records


def gate_table(sim):
    """Return independent copies of recorded gate metadata (seconds, zero-based indices)."""
    return [_plain(record) for record in _history(sim, "gate")]


def pulse_table(sim):
    """Return copies of pulse events, enriched with nominal RF frequencies and phases."""
    return [_enrich_rf(_plain(record), sim.spin_system) for record in _history(sim, "pulse")]


def _gate_targets(record):
    args = record["args"]
    return [int(args[-1])] if record["name"] not in ("CX", "CZ") else [int(args[0]), int(args[1])]


def plot_circuit(sim, *, theme=None, filename=None, show=True):
    """Executed logical calls in record order, not a physical time axis."""
    from matplotlib.patches import Rectangle
    gates = gate_table(sim)
    n = sim.spin_system.n
    fig, axes, style = _axes(theme=theme, figsize=(max(6, min(28, 1.1*len(gates)+2)), max(2.8, .8*n+1.6)))
    ax = axes[0, 0]
    ax.grid(False)
    ax.set_xlim(-.65, len(gates)-.35)
    ax.set_ylim(n-.4, -.6)
    for i in range(n):
        ax.hlines(i, -.6, len(gates)-.4, color=style["grid"], linewidth=1.5)
    for x, gate in enumerate(gates):
        name = gate["name"]
        targets = _gate_targets(gate)
        c = style["colors"][x % len(style["colors"])]
        if name in ("CX", "CZ"):
            control, target = targets
            ax.plot([x, x], [control, target], color=c, lw=1.5)
            ax.scatter(x, control, color=c, s=26, zorder=3)
            if name == "CX":
                ax.scatter(x, target, facecolor=style["bg"], edgecolor=c, s=155, zorder=3)
                ax.plot(x, target, "+", color=c, ms=11, mew=1.5, zorder=4)
                continue
            box_y, label = target, "Z"
        else:
            box_y = targets[0]
            label = name
            if name in ("RX", "RY", "RZ"):
                label += "\n" + f"{gate['args'][0]:.3g}"
        ax.add_patch(Rectangle((x-.32, box_y-.31), .64, .62, facecolor=style["bg"], edgecolor=c, linewidth=1.5, zorder=3))
        ax.text(x, box_y, label, ha="center", va="center", fontsize=9, color=style["ink"], zorder=4)
    ax.set_yticks(range(n), [f"q{i} · {sim.spin_system.nucleus_species[i]}" for i in range(n)])
    ax.set_xticks([])
    ax.set_title("Executed logical circuit")
    for spine in ax.spines.values():
        spine.set_visible(False)
    return _finish(fig, style, filename, show)


def _window(events, time_range):
    if time_range is None:
        return events, min(e["start"] for e in events), max(e["end"] for e in events)
    lo, hi = map(float, time_range)
    if not np.isfinite([lo, hi]).all() or hi <= lo:
        raise ValueError("time_range must be (start, end) in seconds with end > start")
    return [e for e in events if e["end"] > lo and e["start"] < hi], lo, hi


def _event_graph(sim, events, *, time_range=None, theme=None, filename=None, show=True, title="Physical pulse sequence"):
    events, lo, hi = _window(events, time_range)
    if not events:
        raise ValueError("No pulse events within the requested time range")
    channels = list(map(str, sim.spin_system.channels))
    lanes = [*channels, "Gradient", "Delay"]
    fig, axes, style = _axes(theme=theme, figsize=(12, max(3.5, .75*len(lanes)+1.6)))
    ax = axes[0, 0]
    for i, lane in enumerate(lanes):
        ax.hlines(i, lo*1000, hi*1000, lw=.6, color=style["grid"])
    span = max(hi-lo, 1e-15)
    for e in events:
        kind = e["operation"]
        lane = str(e["channel"]) if kind == "rf" else "Gradient" if kind == "gradient" else "Delay"
        j = lanes.index(lane)
        color = style["colors"][j % len(style["colors"])]
        if kind == "delay":
            color = style["grid"]
        start, end = max(lo, e["start"]), min(hi, e["end"])
        width = max(0, end-start)
        ax.broken_barh([(start*1000, width*1000)], (j-.29, .58), facecolors=color, edgecolors="none", alpha=.85)
        # A real-time bar may be subpixel at wide zoom. A line marks the true start,
        # but does not inflate duration or suggest a longer pulse.
        if width/span < .003:
            ax.vlines(start*1000, j-.3, j+.3, color=color, lw=.7)
        if width/span > .07:
            label = (f"q{e['target']} · {e['amplitude']:.3g} Hz\n{e['phase_deg']:.0f}° · Δ {e['carrier_reference_offset']:.3g} Hz"
                     if kind == "rf" else f"{e['strength']:.3g} T/m" if kind == "gradient" else "Delay")
            ax.text((start+end)*500, j, label, fontsize=7, ha="center", va="center", color=style["ink"])
    ax.set_yticks(range(len(lanes)), lanes)
    ax.set_ylim(len(lanes)-.4, -.6)
    ax.set_xlim(lo*1000, max(hi, lo+1e-12)*1000)
    ax.set(xlabel="Simulation time (ms)", title=title)
    return _finish(fig, style, filename, show)


def plot_pulses(sim, *, time_range=None, theme=None, filename=None, show=True):
    """Real-time RF, delay and gradient timeline. Zoom with time_range in seconds."""
    return _event_graph(sim, pulse_table(sim), time_range=time_range, theme=theme,
                        filename=filename, show=show)


def plot_gate_pulses(sim, gate_index, *, theme=None, filename=None, show=True):
    gates, pulses = gate_table(sim), pulse_table(sim)
    g = gates[gate_index]
    a, b = g.get("pulse_start"), g.get("pulse_end")
    if a is None or b is None or not 0 <= a < b <= len(pulses):
        raise ValueError("No linked pulse records for this gate; enable both gate and pulse history")
    if not _same_time(pulses[a]["start"], g["start"]) or not _same_time(pulses[b-1]["end"], g["end"]):
        raise ValueError("Pulse indices do not match recorded gate timing")
    return _event_graph(sim, pulses[a:b], theme=theme, filename=filename, show=show,
                        title=f"Gate {gate_index}: {g['name']} · physical pulses")


def _rf_profile(sim, key, ylabel, title, *, channel=None, time_range=None,
                theme=None, filename=None, show=True):
    records = pulse_table(sim)
    events, lo, hi = _window(records, time_range)
    channels = _channels(sim.spin_system, channel)
    fig, axes, style = _axes(len(channels), 1, theme=theme)
    for i, ch in enumerate(channels):
        ax = axes[i, 0]
        c = style["colors"][i % len(style["colors"])]
        rf = [p for p in events if p["operation"] == "rf" and p["channel"] == ch]
        for p in rf:
            start, end = max(lo, p["start"]), min(hi, p["end"])
            value = p[key]
            ax.hlines(value, start*1000, end*1000, color=c, lw=2)
            ax.scatter(start*1000, value, color=c, s=8)
        if key == "amplitude":
            # Baseline denotes no commanded RF on this channel.
            cursor = lo
            for p in rf:
                start, end = max(lo, p["start"]), min(hi, p["end"])
                ax.hlines(0, cursor*1000, start*1000, color=c, lw=.8)
                cursor = end
            ax.hlines(0, cursor*1000, hi*1000, color=c, lw=.8)
        if not rf:
            ax.text(.5, .5, "No RF events in range", transform=ax.transAxes, ha="center", color=style["ink"])
        ax.set_xlim(lo*1000, max(lo+1e-12, hi)*1000)
        ax.set(xlabel="Simulation time (ms)", ylabel=ylabel, title=f"{ch} · {title}")
    return _finish(fig, style, filename, show)


def plot_rf_amplitude(sim, *, channel=None, time_range=None, theme=None, filename=None, show=True):
    return _rf_profile(sim, "amplitude", "Commanded nutation rate (Hz)", "RF amplitude",
                       channel=channel, time_range=time_range, theme=theme, filename=filename, show=show)


def plot_rf_phase(sim, *, channel=None, time_range=None, theme=None, filename=None, show=True):
    return _rf_profile(sim, "phase_deg", "Commanded phase (degrees)", "RF phase",
                       channel=channel, time_range=time_range, theme=theme, filename=filename, show=show)


def plot_rf_frequency(sim, *, reference="channel", channel=None, time_range=None, theme=None, filename=None, show=True):
    choices = {"channel": ("carrier_reference_offset", "Channel-reference offset (Hz)"),
               "target": ("carrier_offset", "Target-relative offset (Hz)"),
               "absolute": ("carrier_frequency", "Signed carrier frequency (Hz)")}
    if reference not in choices:
        raise ValueError("reference must be 'channel', 'target' or 'absolute'")
    key, ylabel = choices[reference]
    return _rf_profile(sim, key, ylabel, "RF frequency", channel=channel, time_range=time_range,
                       theme=theme, filename=filename, show=show)


def plot_gradients(sim, *, time_range=None, theme=None, filename=None, show=True):
    events, lo, hi = _window(pulse_table(sim), time_range)
    fig, axes, style = _axes(theme=theme)
    ax = axes[0, 0]
    tx, gy = [lo], [0.]
    for p in events:
        if p["operation"] == "gradient":
            start, end = max(lo, p["start"]), min(hi, p["end"])
            tx.extend([start, end, end])
            gy.extend([p["strength"], p["strength"], 0.])
    tx.append(hi)
    gy.append(0.)
    ax.step(np.array(tx)*1000, gy, where="post", color=style["colors"][1])
    ax.set(title="Applied gradient waveform", xlabel="Simulation time (ms)", ylabel="Gradient (T/m)")
    return _finish(fig, style, filename, show)


def _durations(events, names, *, title, theme=None, filename=None, show=True):
    fig, axes, style = _axes(theme=theme, figsize=(max(6, min(24, .4*len(events))), 4))
    ax = axes[0, 0]
    ax.bar(range(len(events)), [e["duration"]*1000 for e in events], color=style["colors"][0])
    ax.set_xticks(range(len(events)), names, rotation=90, fontsize=7)
    ax.set(ylabel="Duration (ms)", title=title)
    return _finish(fig, style, filename, show)


def plot_gate_durations(sim, *, theme=None, filename=None, show=True):
    events = gate_table(sim)
    return _durations(events, [f"{i}: {g['name']}" for i, g in enumerate(events)],
                      title="Gate durations", theme=theme, filename=filename, show=show)


def plot_pulse_durations(sim, *, theme=None, filename=None, show=True):
    events = pulse_table(sim)
    return _durations(events, [f"{i}: {p['operation']}" for i, p in enumerate(events)],
                      title="Physical event durations", theme=theme, filename=filename, show=show)


# Discrete state history -----------------------------------------------------

def _state_series(sim, effective=None):
    records = _history(sim, "state")
    eps = _epsilon(sim)
    if effective is None:
        effective = eps is not None
    arrays = [_state_array(p["rho"], effective, eps)[0] for p in records]
    return np.array([p["time"] for p in records]), np.stack(arrays), "Effective" if effective else "Physical"


def plot_state_at(sim, index, *, effective=None, theme=None, filename=None, show=True):
    p = _history(sim, "state")[index]
    eps = _epsilon(sim)
    a, label = _state_array(p["rho"], effective, eps)
    return plotmatrix(a, title=f"{label} state · snapshot {index} · {p['time']*1000:.6g} ms",
                      theme=theme, filename=filename, show=show)


def _series_plot(t, values, labels, ylabel, title, *, theme=None, filename=None, show=True):
    fig, axes, style = _axes(theme=theme, figsize=(9, 4.1))
    ax = axes[0, 0]
    values = np.asarray(values)
    if values.ndim == 1:
        values = values[:, None]
    for i, label in enumerate(labels):
        # Connected data points are a guide; only actual recorded samples are used.
        ax.plot(t*1000, values[:, i], ".-", lw=.85, ms=3, color=style["colors"][i % len(style["colors"])], label=label)
    ax.set(xlabel="Recorded simulation time (ms)", ylabel=ylabel, title=title)
    _legend(ax, style, ncols=max(1, min(4, len(labels)//4+1)))
    return _finish(fig, style, filename, show)


def plot_population_evolution(sim, *, states=None, effective=None, theme=None, filename=None, show=True):
    t, a, label = _state_series(sim, effective)
    ids = _indices(states, a.shape[-1], "basis state")
    names = _basis_labels(a.shape[-1])
    return _series_plot(t, np.diagonal(a, axis1=1, axis2=2).real[:, ids], [names[i] for i in ids],
                        "Population", label + " population evolution", theme=theme, filename=filename, show=show)


def _element_list(elements, d):
    if elements is None:
        elements = [(0, d-1)]
    elif len(elements) == 2 and all(isinstance(i, (int, np.integer)) for i in elements):
        elements = [elements]
    result = []
    for i, j in elements:
        _indices([i, j], d, "matrix element")
        result.append((int(i), int(j)))
    if not result:
        raise ValueError("Specify one or more matrix elements")
    return result


def _history_elements(t, a, elements, component, title, *, theme=None, filename=None, show=True):
    pairs = _element_list(elements, a.shape[-1])
    values, names = [], []
    for i, j in pairs:
        for y, part, _ in _parts(a[:, i, j], component, True):
            values.append(y)
            names.append(f"ρ[{i},{j}] · {part}")
    return _series_plot(t, np.column_stack(values), names, "Matrix entry", title,
                        theme=theme, filename=filename, show=show)


def plot_coherence_evolution(sim, *, elements=None, component="both", effective=None,
                             theme=None, filename=None, show=True):
    t, a, label = _state_series(sim, effective)
    return _history_elements(t, a, elements, component, label + " coherence evolution",
                             theme=theme, filename=filename, show=show)


def plot_bloch_trajectory(sim, *, spins=None, effective=None, theme=None, filename=None, show=True):
    import matplotlib.pyplot as plt
    t, a, label = _state_series(sim, effective)
    n = _qubits(a[0])
    ids = _indices(spins, n, "spin")
    b = np.array([_bloch(x, n) for x in a])
    style = _style(theme)
    fig = plt.figure(figsize=(4.2*min(3,len(ids)), 4.2*((len(ids)+2)//3)), facecolor=style["bg"], layout="constrained")
    u, v = np.linspace(0, 2*np.pi, 20), np.linspace(0, np.pi, 12)
    for k, i in enumerate(ids, 1):
        ax = fig.add_subplot((len(ids)+2)//3, min(3,len(ids)), k, projection="3d", facecolor=style["bg"])
        ax.plot_wireframe(np.outer(np.cos(u), np.sin(v)), np.outer(np.sin(u), np.sin(v)),
                          np.outer(np.ones_like(u), np.cos(v)), color=style["grid"], linewidth=.5)
        r = b[:, i, :]
        ax.plot(*r.T, ".-", lw=1, ms=3, color=style["colors"][k % len(style["colors"])])
        ax.scatter(*r[0], color=style["colors"][1], s=24, label="Start")
        ax.scatter(*r[-1], color=style["colors"][0], s=24, label="End")
        lim = max(1.1, np.max(abs(r))*1.1)
        ax.set(xlim=(-lim,lim),ylim=(-lim,lim),zlim=(-lim,lim),xlabel="X",ylabel="Y",zlabel="Z")
        ax.tick_params(colors=style["ink"])
        for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
            axis.label.set_color(style["ink"])
            axis.pane.set_facecolor(style["bg"])
        ax.set_title(f"q{i}", color=style["ink"])
        ax.set_box_aspect((1,1,1))
        _legend(ax, style)
    return _finish(fig, style, filename, show, label + " recorded Bloch trajectory")


def plot_purity_evolution(sim, *, effective=None, theme=None, filename=None, show=True):
    t, a, label = _state_series(sim, effective)
    purity = np.sum(abs(a)**2, axis=(1,2))
    return _series_plot(t, purity, ["Tr(ρ†ρ)"], "Purity / squared Hilbert–Schmidt norm",
                        label + " state purity", theme=theme, filename=filename, show=show)


def plot_expectation_evolution(sim, operator, *, effective=None, theme=None, filename=None, show=True):
    t, a, label = _state_series(sim, effective)
    op = _pauli(operator, _qubits(a[0])) if isinstance(operator, str) else _matrix(operator, shape=a[0].shape)
    values = np.einsum("tij,ji->t", a, op)
    parts = _parts(values, "both" if np.max(abs(values.imag)) > 1e-12 else "real", True)
    return _series_plot(t, np.column_stack([p[0] for p in parts]), [p[1] for p in parts],
                        "Expectation", label + " observable evolution", theme=theme, filename=filename, show=show)


def plot_polarization_evolution(sim, *, index=0, theme=None, filename=None, show=True):
    t, a, _ = _state_series(sim, False)
    _indices(index, a.shape[-1], "basis state")
    values = [state.polarization(r, index) for r in a]
    return _series_plot(t, values, [f"Basis {index}"], "PPS-equivalent polarization",
                        "Population-derived polarization", theme=theme, filename=filename, show=show)


def plot_pps_preparation(sim, *, index=None, theme=None, filename=None, show=True):
    """Show all recorded preparation populations and the chosen anchor's PPS residual."""
    records = _history(sim, "state")
    prep = [r for r in records if r.get("source") == "prepare"]
    if not prep:
        raise ValueError("No recorded PPS preparation; enable state history and run sim.prepare(...)")
    if records[0].get("operation") == "thermal":
        prep.insert(0, records[0])
    a = np.stack([r["rho"] for r in prep])
    t = np.array([r["time"] for r in prep])*1000
    d = a.shape[-1]
    index = int(np.argmax(np.diag(a[0]).real)) if index is None else index
    _indices(index, d, "basis state")
    pops = np.diagonal(a, axis1=1, axis2=2).real - 1/d
    errors = np.array([state.pps_error(r, index) for r in a])
    errors[~np.isfinite(errors)] = np.nan
    fig, axes, style = _axes(2, 1, theme=theme, figsize=(9, 7))
    for i in range(d):
        axes[0,0].plot(t, pops[:,i], ".-", lw=.8, ms=3, color=style["colors"][i%len(style["colors"])], label=_basis_labels(d)[i])
    axes[0,0].set(title="Recorded preparation populations", ylabel="Population − 1/d", xlabel="Time (ms)")
    _legend(axes[0,0], style)
    axes[1,0].plot(t, errors, ".-", color=style["colors"][1], lw=1)
    axes[1,0].set(title=f"PPS residual relative to basis {_basis_labels(d)[index]} (undefined points omitted)",
                  ylabel="Relative error", xlabel="Time (ms)")
    return _finish(fig, style, filename, show)


def animate_state(sim, *, effective=None, interval=200, theme=None, filename=None, show=True):
    """Animate actual snapshots. Returns the FuncAnimation (GIF/MP4 saving optional)."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    t, a, label = _state_series(sim, effective)
    fig, axes, style = _axes(1, 2, theme=theme)
    lim = max(1e-15, np.max(abs(a.real)), np.max(abs(a.imag)))
    im = [_heat(axes[0,0],fig,a[0].real,style,"Real",limit=lim),
          _heat(axes[0,1],fig,a[0].imag,style,"Imaginary",limit=lim)]
    heading = fig.suptitle("", color=style["ink"])
    def update(i):
        im[0].set_data(a[i].real)
        im[1].set_data(a[i].imag)
        heading.set_text(f"{label} state · snapshot {i} · {t[i]*1000:.6g} ms")
        return *im, heading
    animation = FuncAnimation(fig, update, frames=len(t), interval=interval, repeat=False)
    fig._nmr_animation = animation
    if filename is not None:
        path = Path(filename).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        animation.save(path)
    if show:
        plt.show()
    return animation


# Hamiltonian inspection -----------------------------------------------------

def _static_terms(ss):
    ss = _ss(ss)
    return {"H_lab": hamiltonian.laboratory(ss),
            "H_zeeman": hamiltonian.zeeman(ss),
            "H_cs": hamiltonian.chemical_shift(ss),
            "H_J": hamiltonian.coupling(ss),
            "H_inhomogeneity": hamiltonian.field_inhomogeneity(ss),
            "H_internal": hamiltonian.internal(ss)}


def _term(terms, name):
    if name not in terms:
        raise ValueError(f"Unknown Hamiltonian term {name!r}; choices: {', '.join(terms)}")
    return terms[name]


def _units(a, units):
    if units == "Hz":
        return np.asarray(a)/(2*np.pi)
    if units == "rad/s":
        return np.asarray(a)
    raise ValueError("units must be 'Hz' or 'rad/s'")


def plot_hamiltonian(sim, *, term="H_internal", units="Hz", theme=None, filename=None, show=True):
    """Plot a static nominal Hamiltonian, not a synthesized pulse event."""
    a = _units(_term(_static_terms(sim), term), units)
    return plotmatrix(a, title=f"{term} ({units})", theme=theme, filename=filename, show=show)


def plot_hamiltonian_terms(sim, *, terms=None, units="Hz", theme=None, filename=None, show=True):
    """Static terms, with separate symmetric scales so weak couplings stay visible."""
    values = _static_terms(sim)
    names = list(values) if terms is None else [terms] if isinstance(terms, str) else list(terms)
    if not names:
        raise ValueError("Choose at least one Hamiltonian term")
    arrays = [_units(_term(values, name), units) for name in names]
    return _matrix_grid(arrays, [f"{n} ({units})" for n in names], shared=False,
                        theme=theme, filename=filename, show=show)


def _endpoint(record, endpoint):
    if endpoint not in ("first", "last"):
        raise ValueError("Recorded Hamiltonian endpoints are 'first' and 'last'")
    return record[endpoint]


def plot_hamiltonian_at(sim, index, *, term="H_total", endpoint="first", units="Hz",
                        theme=None, filename=None, show=True):
    h = _history(sim, "hamiltonian")[index]
    a = _units(_term(_endpoint(h, endpoint), term), units)
    return plotmatrix(a, title=f"Event {index} · {h['operation']} · {term} ({units}), {endpoint} region",
                      theme=theme, filename=filename, show=show)


def plot_hamiltonian_evolution(sim, *, term="H_total", endpoint="both", units="Hz",
                               theme=None, filename=None, show=True):
    records = _history(sim, "hamiltonian")
    points = ["first", "last"] if endpoint == "both" else [endpoint]
    fig, axes, style = _axes(theme=theme, figsize=(9,4))
    ax = axes[0,0]
    for i, point in enumerate(points):
        c = style["colors"][i]
        for j, record in enumerate(records):
            norm = np.linalg.norm(_units(_term(_endpoint(record, point), term), units))
            ax.hlines(norm, record["start"]*1000, record["end"]*1000, color=c, lw=1.4,
                      label=point if j == 0 else None)
            ax.scatter(record["start"]*1000, norm, color=c, s=10)
    ax.set(xlabel="Simulation time (ms)", ylabel=f"Frobenius norm ({units})", title=f"Recorded {term} norms (event frames)")
    _legend(ax, style)
    return _finish(fig, style, filename, show)


def plot_energy_levels(ss, *, term="H_internal", units="Hz", theme=None, filename=None, show=True):
    values = np.linalg.eigvalsh(_units(_term(_static_terms(ss), term), units))
    fig, axes, style = _axes(theme=theme)
    ax = axes[0,0]
    ax.hlines(values, np.arange(len(values))-.28, np.arange(len(values))+.28, color=style["colors"][0], lw=2)
    ax.set(xlabel="Sorted eigenvalue index", ylabel=f"Eigenvalue ({units})", title=term + " eigenspectrum")
    return _finish(fig, style, filename, show)


def plot_energy_evolution(sim, *, term="H_total", endpoint="first", units="Hz", theme=None, filename=None, show=True):
    """Sorted eigenvalues within recorded event frames, not tracked eigenstates."""
    records = _history(sim, "hamiltonian")
    fig, axes, style = _axes(theme=theme, figsize=(9,4.3))
    ax = axes[0,0]
    for r in records:
        values = np.linalg.eigvalsh(_units(_term(_endpoint(r, endpoint), term), units))
        for j, v in enumerate(values):
            color = style["colors"][j % len(style["colors"])]
            ax.hlines(v, r["start"]*1000, r["end"]*1000, color=color, lw=1)
            ax.scatter(r["start"]*1000, v, color=color, s=7)
    ax.set(xlabel="Simulation time (ms)", ylabel=f"Eigenvalue ({units})",
           title=f"Event-frame {term} eigenvalues · {endpoint} region")
    return _finish(fig, style, filename, show)


def plot_couplings(ss, *, theme=None, filename=None, show=True):
    ss = _ss(ss)
    a = np.array([[ss.get_coupling(i,j) if i != j else 0 for j in range(ss.n)] for i in range(ss.n)])
    fig, axes, style = _axes(theme=theme)
    ax = axes[0,0]
    _heat(ax, fig, a, style, "Scalar J couplings (Hz)", basis=False)
    labels = [f"q{i}" for i in range(ss.n)]
    ax.set_xticks(range(ss.n), labels)
    ax.set_yticks(range(ss.n), labels)
    if ss.n <= 10:
        for i in range(ss.n):
            for j in range(ss.n):
                ax.text(j,i,f"{a[i,j]:.4g}",ha="center",va="center",fontsize=8,
                        color="black" if abs(a[i,j]) < .65*max(np.max(abs(a)),1e-15) else "white")
    return _finish(fig, style, filename, show)


def plot_coupling_graph(ss, *, theme=None, filename=None, show=True):
    ss = _ss(ss)
    fig, axes, style = _axes(theme=theme, figsize=(6,5.5))
    ax = axes[0,0]
    theta = np.pi/2 + 2*np.pi*np.arange(ss.n)/ss.n
    xy = np.column_stack([np.cos(theta), np.sin(theta)]) if ss.n > 1 else np.zeros((1,2))
    for (i,j), J in ss.couplings.items():
        if not J:
            continue
        ax.plot(xy[[i,j],0], xy[[i,j],1], color=style["grid"], lw=1.6 if J > 0 else 1.2, ls="-" if J > 0 else "--", zorder=1)
        mid = xy[[i,j]].mean(axis=0)
        ax.text(*mid, f"{J:.4g} Hz", color=style["ink"], fontsize=8, ha="center", va="center",
                bbox=dict(facecolor=style["bg"], edgecolor="none", alpha=.9, pad=1))
    for i, (x,y) in enumerate(xy):
        c = style["colors"][list(ss.channels).index(ss.nucleus_species[i]) % len(style["colors"])]
        ax.scatter(x,y,s=500,color=c,zorder=3,edgecolor=style["bg"])
        ax.text(x,y,f"q{i}",color=style["bg"],ha="center",va="center",weight="bold",zorder=4)
        ax.text(x*1.19,y*1.19-.04,str(ss.nucleus_species[i]),color=style["ink"],ha="center",va="center",fontsize=9)
    ax.set(xlim=(-1.42,1.42),ylim=(-1.42,1.42),title="Scalar coupling connectivity")
    ax.set_aspect("equal")
    ax.axis("off")
    return _finish(fig, style, filename, show)


# Tomography -----------------------------------------------------------------

def _tomo_array(rho, epsilon):
    return _state_array(rho, effective=epsilon is not None, epsilon=epsilon)[0]


def plot_tomography(reconstructed, *, epsilon=None, theme=None, filename=None, show=True):
    """Plot supplied reconstructed density matrix; pass PPS epsilon for effective view."""
    a = _tomo_array(reconstructed, epsilon)
    label = "Effective" if epsilon is not None else "Physical"
    return plotmatrix(a, title=label + " tomographically reconstructed state", theme=theme, filename=filename, show=show)


def compare_tomography(reference, reconstructed, *, epsilon=None, theme=None, filename=None, show=True):
    a, b = _tomo_array(reference, epsilon), _tomo_array(reconstructed, epsilon)
    _matrix(b, shape=a.shape)
    label = "Effective" if epsilon is not None else "Physical"
    return _matrix_grid([a,b,b-a],[label+" reference",label+" reconstructed","Reconstruction − reference"],
                        theme=theme, filename=filename, show=show)


def plot_tomography_error(reference, reconstructed, *, epsilon=None, theme=None, filename=None, show=True):
    a, b = _tomo_array(reference, epsilon), _tomo_array(reconstructed, epsilon)
    _matrix(b, shape=a.shape)
    return _matrix_grid([b-a], ["Reconstruction − reference"], theme=theme, filename=filename, show=show)


def tomography_diagnostics(reference, reconstructed, *, epsilon=None):
    """Residual norms always; squared Uhlmann fidelity and trace distance for valid states only."""
    a, b = _tomo_array(reference, epsilon), _tomo_array(reconstructed, epsilon)
    _matrix(b, shape=a.shape)
    info_a, info_b = state_diagnostics(a, effective=False), state_diagnostics(b, effective=False)
    if epsilon is not None:
        info_a["state"] = info_b["state"] = "effective"
    delta = b-a
    denom = np.linalg.norm(a-np.eye(len(a))/len(a))
    out = dict(reference=info_a, reconstructed=info_b, residual_norm=float(np.linalg.norm(delta)),
               relative_deviation_error=None if denom <= 1e-15 else float(np.linalg.norm(delta)/denom),
               max_element_error=float(np.max(abs(delta))), fidelity=None, trace_distance=None)
    if info_a["valid"] and info_b["valid"]:
        ea, ua = np.linalg.eigh((a+a.conj().T)/2)
        sqrt_a = (ua*np.sqrt(np.maximum(ea,0)))@ua.conj().T
        product = sqrt_a@b@sqrt_a
        ev = np.linalg.eigvalsh((product+product.conj().T)/2)
        out["fidelity"] = float(np.clip(np.sum(np.sqrt(np.maximum(ev,0)))**2,0,1))
        out["trace_distance"] = float(.5*np.sum(abs(np.linalg.eigvalsh((delta+delta.conj().T)/2))))
    return out


# Spatial sample and noise ---------------------------------------------------

def _spatial(sim):
    z = np.array(sim.positions, dtype=float)
    systems = sim.spatial_systems
    if len(z) != len(systems) or not len(z):
        raise ValueError("Invalid spatial ensemble")
    return z, systems


def plot_field_inhomogeneity(sim, *, theme=None, filename=None, show=True):
    """Local B0 deviations from the nominal system (microtesla)."""
    z, systems = _spatial(sim)
    offset = np.array([s.field_offset for s in systems])-sim.spin_system.field_offset
    fig, axes, style = _axes(theme=theme)
    ax = axes[0,0]
    ax.plot(z*1000, offset*1e6, ".-", color=style["colors"][0], ms=4)
    ax.set(xlabel="Sample position (mm)", ylabel="Local B₀ deviation (µT)", title="Spatial B₀ inhomogeneity")
    return _finish(fig, style, filename, show)


def plot_rf_inhomogeneity(sim, *, theme=None, filename=None, show=True):
    """Local B1 multipliers; separate traces include fixed channel calibration error."""
    z, systems = _spatial(sim)
    fig, axes, style = _axes(theme=theme)
    ax = axes[0,0]
    for i,ch in enumerate(sim.spin_system.channels):
        values = [s.rf_scale*(1+s.rf_amplitude_error[ch]) for s in systems]
        ax.plot(z*1000,values,".-",ms=4,label=str(ch),color=style["colors"][i%len(style["colors"])])
    ax.axhline(1,color=style["grid"],lw=.8)
    ax.set(xlabel="Sample position (mm)",ylabel="Effective RF amplitude / commanded amplitude",title="Spatial RF profile including calibration")
    _legend(ax,style)
    return _finish(fig,style,filename,show)


def _spatial_states(sim, effective):
    z, _ = _spatial(sim)
    eps = _epsilon(sim)
    rows = [_state_array(r, effective, eps) for r in sim.rhos]
    if len(rows) != len(z):
        raise ValueError("Spatial density matrix count does not match positions")
    return z, np.stack([p[0] for p in rows]), rows[0][1]


def plot_spatial_magnetization(sim, *, spins=None, effective=False, theme=None, filename=None, show=True):
    """Local single-spin dimensionless Bloch components (not calibrated bulk magnetization)."""
    z,a,label = _spatial_states(sim,effective)
    n = _qubits(a[0])
    ids = _indices(spins,n,"spin")
    b = np.asarray([_bloch(r,n) for r in a])
    fig,axes,style = _axes(len(ids),1,theme=theme)
    for row,i in enumerate(ids):
        ax = axes[row,0]
        for k,axis in enumerate("XYZ"):
            ax.plot(z*1000,b[:,i,k],".-",lw=.9,ms=3,color=style["colors"][k],label=axis)
        ax.set(title=f"{label} q{i} · {sim.spin_system.nucleus_species[i]}",xlabel="Position (mm)",ylabel="Pauli expectation")
        _legend(ax,style)
    return _finish(fig,style,filename,show)


def plot_spatial_phase(sim, *, element=None, effective=False, theme=None, filename=None, show=True):
    """Magnitude and phase of one off-diagonal matrix entry across regions."""
    z,a,label = _spatial_states(sim,effective)
    i,j = _element_list(element,a.shape[-1])[0]
    y = a[:,i,j]
    mag = abs(y)
    phase = np.where(mag > max(1e-15,mag.max()*1e-12), np.angle(y,deg=True),np.nan)
    fig,axes,style = _axes(2,1,theme=theme)
    axes[0,0].plot(z*1000,mag,".-",color=style["colors"][0],ms=3)
    axes[0,0].set(title=f"{label} ρ[{i},{j}] magnitude",ylabel="Magnitude",xlabel="Position (mm)")
    axes[1,0].plot(z*1000,phase,".",color=style["colors"][1],ms=4)
    axes[1,0].set(title="Wrapped coherence phase (undefined points omitted)",ylabel="Phase (degrees)",xlabel="Position (mm)",ylim=(-185,185))
    return _finish(fig,style,filename,show)


def plot_ensemble_state(sim, *, elements=None, component="both", effective=False,
                         theme=None, filename=None, show=True):
    z,a,label = _spatial_states(sim,effective)
    fig,axes,style = _axes(theme=theme,figsize=(9,4))
    ax = axes[0,0]
    for k,(i,j) in enumerate(_element_list(elements,a.shape[-1])):
        for y,part,ls in _parts(a[:,i,j],component,True):
            ax.plot(z*1000,y,ls=ls,marker=".",ms=3,lw=.9,color=style["colors"][k%len(style["colors"])],label=f"ρ[{i},{j}] · {part}")
    ax.set(title=label+" spatial density matrix entries",xlabel="Position (mm)",ylabel="Matrix entry")
    _legend(ax,style)
    return _finish(fig,style,filename,show)


def plot_relaxation(ss, *, duration=None, points=400, theme=None, filename=None, show=True):
    """Illustrative isolated-spin relaxation envelopes, not a simulated experiment."""
    ss = _ss(ss)
    duration = 5*max(np.max(ss.T1),np.max(ss.T2)) if duration is None else _finite(duration,"duration")
    if duration <= 0 or points < 2:
        raise ValueError("duration must be positive and points >= 2")
    t = np.linspace(0,duration,points)
    fig,axes,style = _axes(1,2,theme=theme)
    for i in range(ss.n):
        color = style["colors"][i%len(style["colors"])]
        name = f"q{i} · {ss.nucleus_species[i]}"
        axes[0,0].plot(t,1-np.exp(-t/ss.T1[i]),color=color,label=name)
        axes[0,1].plot(t,np.exp(-t/ss.T2[i]),color=color,label=name)
    axes[0,0].set(title="T₁ recovery from saturation",xlabel="Time (s)",ylabel="Normalized longitudinal recovery")
    axes[0,1].set(title="T₂ transverse decay",xlabel="Time (s)",ylabel="Normalized coherence")
    for ax in axes.flat:
        _legend(ax,style)
    return _finish(fig,style,filename,show,"Isolated-spin relaxation model")


def system_info(ss):
    """Return nominal spin-system units and settings, without printing."""
    ss = _ss(ss)
    return dict(n=ss.n, dimension=ss.dim, B0_T=float(ss.B0), temperature_K=float(ss.temperature),
                evolution_mode=ss.evolution_mode, channels=list(map(str,ss.channels)),
                species=list(map(str,ss.nucleus_species)), chemical_shifts_ppm=np.array(ss.chemical_shifts,copy=True),
                gamma_rad_s_T=np.array(ss.gamma,copy=True), T1_s=np.array(ss.T1,copy=True),
                T2_s=np.array(ss.T2,copy=True), resonance_hz=np.array([ss.resonance_frequency(i) for i in range(ss.n)]),
                reference_hz=np.array(ss.reference_frequency,copy=True),
                couplings_hz=dict(ss.couplings))


def noise_info(sim):
    """Return current noise configuration; no claim of experimental calibration."""
    return dict(field_inhomogeneity_T=float(sim.field_inhomogeneity),
                rf_inhomogeneity=float(sim.rf_inhomogeneity), receiver_noise=float(sim.receiver_noise),
                rf_amplitude_error=dict(sim.spin_system.rf_amplitude_error),
                rf_phase_error_rad=dict(sim.spin_system.rf_phase_error),
                sample_regions=len(sim.positions), positions_m=np.array(sim.positions,copy=True),
                gradient_strength_T_m=float(sim.gradient_strength), gradient_duration_s=float(sim.gradient_duration),
                evolution_mode=sim.spin_system.evolution_mode,
                T1_s=np.array(sim.spin_system.T1,copy=True), T2_s=np.array(sim.spin_system.T2,copy=True))
