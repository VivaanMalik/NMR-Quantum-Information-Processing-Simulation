"""Offline NMR QIP results viewer; ideal gates and simulated shots are references only."""
import json
from pathlib import Path
import webbrowser

import numpy as np
from scipy.signal import find_peaks

from . import hamiltonian, operators


def _complex(a):
    a = np.asarray(a, dtype=complex)
    return {'re': a.real.tolist(), 'im': a.imag.tolist()}


def _json_value(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x).__name__)


def _effective(rho, eps):
    if not np.isfinite(eps) or abs(eps) < 1e-15:
        return None
    eye = np.eye(len(rho))/len(rho)
    return eye + (rho-eye)/eps


def _validity(rho):
    h = (rho+rho.conj().T)/2
    eig = np.linalg.eigvalsh(h)
    tr = np.trace(rho)
    herm = float(np.linalg.norm(rho-rho.conj().T))
    valid = bool(abs(tr-1) < 1e-8 and herm < 1e-8 and eig.min() >= -1e-8)
    p = np.maximum(eig, 0)
    p = p[p>0]
    return dict(trace=float(tr.real), trace_error=float(abs(tr-1)), hermiticity=herm,
                min_eigenvalue=float(eig.min()), valid=valid,
                purity=float(np.trace(h@h).real),
                entropy=float(-np.sum(p*np.log2(p))) if valid else None)


def _fidelity(a,b):
    if not (_validity(a)['valid'] and _validity(b)['valid']):
        return None
    w,v = np.linalg.eigh((a+a.conj().T)/2)
    root = (v*np.sqrt(np.maximum(w,0)))@v.conj().T
    z = root@b@root
    f = np.sum(np.sqrt(np.maximum(np.linalg.eigvalsh((z+z.conj().T)/2),0)))**2
    return float(np.clip(f,0,1))


def _compare(a,b,eps):
    diff = a-b
    ae,be = _effective(a,eps),_effective(b,eps)
    d = len(a)
    ref = b-np.eye(d)/d
    return dict(fidelity=_fidelity(a,b), frobenius=float(np.linalg.norm(diff)),
                trace_distance=float(np.linalg.norm(diff,ord='nuc')/2),
                effective_fidelity=None if ae is None else _fidelity(ae,be),
                effective_error=None if ae is None else float(np.linalg.norm(ae-be)),
                relative_deviation_error=float(np.linalg.norm(diff)/np.linalg.norm(ref)) if np.linalg.norm(ref)>1e-15 else None)


def _ideal(op,n):
    name,args = op['name'],op['args']
    if name in ('CX','CZ'):
        c,t = map(int,args)
        p0 = operators.embed(np.diag([1,0]),c,n)
        p1 = operators.embed(np.diag([0,1]),c,n)
        return p0 + p1 @ operators.embed(operators.X if name=='CX' else operators.Z,t,n)
    if name in ('RX','RY','RZ'):
        angle,target = args
        p = {'RX':operators.X,'RY':operators.Y,'RZ':operators.Z}[name]
        u = np.cos(angle/2)*np.eye(2)-1j*np.sin(angle/2)*p
    else:
        target = args[0]
        u = {'X':operators.X,'Y':operators.Y,'Z':operators.Z,
             'H':(operators.X+operators.Z)/np.sqrt(2),'S':np.diag([1,1j]),
             'T':np.diag([1,np.exp(1j*np.pi/4)])}[name]
    if target is not None:
        return operators.embed(u,int(target),n)
    return operators.kron_all([u]*n)


def _snapshot(rho,eps,n,shots,seed):
    e = _effective(rho,eps)
    result = {'physical':_complex(rho),'effective':None if e is None else _complex(e),
              'deviation':_complex(rho-np.eye(len(rho))/len(rho)),
              'validity':_validity(rho),'effective_validity':None if e is None else _validity(e)}
    result['bloch'] = {k: None if a is None else [[float(np.trace(a@operators.embed(p,i,n)).real) for p in (operators.X,operators.Y,operators.Z)] for i in range(n)] for k,a in [('physical',rho),('effective',e)]}
    # Independent synthetic computational-basis measurements of this snapshot.
    # Never sample nonphysical effective states or deviation matrices.
    result['shots'] = {}
    for k,a in [('physical',rho),('effective',e)]:
        if a is None or not _validity(a)['valid']:
            result['shots'][k] = None
            continue
        probs = np.maximum(np.diag(a).real,0)
        probs /= probs.sum()
        result['shots'][k] = np.random.default_rng(seed).multinomial(shots,probs).tolist()
    return result


def _event(e):
    return {**{k:e.get(k) for k in ('type','gate','channel','operation_id')},
            **{k:float(e.get(k,0)) for k in ('start','end','duration','amplitude','phase','carrier_offset')},
            'hamiltonians':{k:_complex(v) for k,v in e.items() if k.startswith('H_')}}


def _transition_groups(transitions, ss, meta, peaks, dwell, td, fft_points):
    """Combine exactly coincident lines and conservatively match FFT maxima.

    The complex coefficients are at t=0, not fitted FFT peak intensities.
    The overlap flag is a resolution/linewidth heuristic, not a spectral fit.
    """
    if transitions is None:
        return None

    phase = float(meta.get('phase', 0))
    sw = 1 / (2 * dwell)
    resolution = 1 / (td * dwell)
    bin_width = 1 / (fft_points * dwell)
    mode = meta.get('evolution_mode', ss.evolution_mode)
    groups = []

    # Exact degeneracies (to numerical precision) contribute coherently.
    for tr in sorted(transitions, key=lambda x: x['hz']):
        hz = tr['hz']
        amplitude = complex(tr['re'], tr['im'])
        linewidth = 0. if mode == 'unitary' else 1/(np.pi * ss.T2[tr['spin']])
        if not groups or abs(hz - groups[-1]['hz']) > 1e-8:
            groups.append(dict(hz=hz, members=[], amplitude=0j, linewidth=0.))
        g = groups[-1]
        g['members'].append(tr)
        g['amplitude'] += amplitude
        g['linewidth'] = max(g['linewidth'], float(linewidth))

    alias_possible = any(not -sw <= g['hz'] < sw for g in groups)
    for i,g in enumerate(groups):
        outside = not -sw <= g['hz'] < sw
        overlap = False
        for j in (i-1, i+1):
            if 0 <= j < len(groups):
                other = groups[j]
                if abs(other['hz'] - g['hz']) < max(
                    resolution, g['linewidth'], other['linewidth']
                ):
                    overlap = True
        g['outside'] = outside
        g['overlap'] = overlap
        g['candidate_indices'] = [] if outside or overlap or alias_possible else [
            k for k,p in enumerate(peaks)
            if abs(g['hz'] - p['hz']) <= max(resolution, bin_width, g['linewidth']/2)
        ]

    # Do not assign a single FFT maximum to multiple nominal lines.
    claims = {}
    for g in groups:
        for k in g['candidate_indices']:
            claims[k] = claims.get(k, 0) + 1

    result = []
    for g in groups:
        amplitude = g['amplitude']
        corrected = amplitude * np.exp(-1j * phase)
        ids = g['candidate_indices']
        candidate = peaks[ids[0]] if len(ids) == 1 and claims[ids[0]] == 1 else None
        flags = []
        if g['outside']:
            flags.append('Outside bandwidth')
        elif alias_possible:
            flags.append('Aliasing possible')
        if len(g['members']) > 1:
            flags.append('Coincident transitions')
        if g['overlap']:
            flags.append('Potential overlap')
        if abs(amplitude) <= 1e-14:
            flags.append('No net initial coherence')
        if candidate is None and not (g['outside'] or g['overlap'] or alias_possible):
            flags.append('No unique FFT match')

        result.append(dict(
            hz=g['hz'], members=g['members'], re=float(amplitude.real),
            im=float(amplitude.imag), magnitude=float(abs(amplitude)),
            in_phase=float(corrected.real),
            phase_deg=float(np.degrees(np.angle(corrected))) if abs(amplitude)>1e-14 else None,
            candidate=candidate, status='; '.join(flags) or 'Candidate match',
        ))
    return result


def _acquisition(readout, ss, meta):
    t, fid, f, spec = map(np.asarray, readout)
    if (t.ndim != 1 or t.shape != fid.shape or f.ndim != 1 or
            f.shape != spec.shape or len(t) < 1 or len(f) < 1):
        raise ValueError('Invalid readout tuple')
    if not all(np.all(np.isfinite(a)) for a in (t, fid, f, spec)):
        raise ValueError('Nonfinite acquisition')
    ch = meta.get('channel')
    if ch is None and len(ss.channels) == 1:
        ch = ss.channels[0]
    if ch not in ss.channels:
        raise ValueError('Supply a channel for the readout')
    i = ss.channel_spins(ch)[0]
    f0 = float(ss.larmor_frequency[i])
    ref = float(ss.reference_chemical_shift[i])
    fc = float(meta.get('carrier_offset', 0))
    hz = (f-ref)*f0/1e6-fc if meta.get('ppm', False) else f
    ppm = ref+(hz+fc)*1e6/f0
    dwell = float(t[1]-t[0]) if len(t)>1 else 1/(2*meta['spectral_width'])
    if dwell <= 0:
        raise ValueError('Acquisition dwell time must be positive')

    mag = np.abs(spec)
    peakidx, _ = find_peaks(mag, prominence=.025*mag.max()) if (
        np.max(np.abs(fid)) > 1e-14 and mag.max() > 0
    ) else ([], {})
    peakidx = sorted(peakidx, key=lambda j: mag[j], reverse=True)[:24]
    peaks = [dict(hz=float(hz[j]), ppm=float(ppm[j]), magnitude=float(mag[j]),
                  re=float(spec[j].real), im=float(spec[j].imag),
                  phase_deg=float(np.degrees(np.angle(spec[j]))))
             for j in peakidx]

    outside = [int(j) for j in ss.channel_spins(ch)
               if abs(ss.offset(j)/(2*np.pi)-fc)+sum(
                   abs(ss.get_coupling(j,k))/2 for k in range(ss.n) if k!=j
               ) >= 1/(2*dwell)]
    groups = _transition_groups(meta.get('transitions'), ss, meta,
                                peaks, dwell, len(t), len(f))
    # The retained arrays and density matrix are not acquisition metadata
    # for the browser. Export the interpreted coefficients instead.
    public_meta = {k:v for k,v in meta.items()
                   if not k.endswith('runtime')
                   and k not in ('rho_at_acquisition', 'source_rho', 'readout_pulses', 'result', 'transitions')}
    return dict(channel=str(ch), times=t.tolist(), fid=_complex(fid),
                hz=hz.tolist(), ppm=ppm.tolist(), spectrum=_complex(spec),
                dwell=dwell, sw=1/(2*dwell), peaks=peaks,
                resolution=1/(len(t)*dwell), transitions=groups,
                initial_signal=dict(re=float(fid[0].real), im=float(fid[0].imag)),
                alias_warning='Possible aliasing on spins '+', '.join(map(str,outside)) if outside else '',
                meta=public_meta)


def _readouts(sim, readout, ppm, carrier_offset, phase, channel):
    if readout is None:
        # Latest recorded acquisition for each species; never invent data.
        readout = {}
        for m in sim.readout_history:
            if m.get('result') is not None and (channel is None or m['channel']==channel):
                readout[m['channel']] = m['result']
    items = list(readout.items()) if isinstance(readout, dict) else [(channel, readout)]
    result = []
    for ch, r in items:
        # Match the actual returned tuple (or its same four array objects),
        # not merely the sample counts, which can repeat across experiments.
        match = next(((i,m) for i,m in enumerate(sim.readout_history)
                      if m.get('result') is r or (
                          m.get('result') is not None and len(r)==4
                          and all(x is y for x,y in zip(m['result'], r))
                      )), None)
        if match is not None:
            idx, meta = match
            if ch is not None and ch != meta['channel']:
                raise ValueError('Readout dictionary channel does not match acquisition')
            meta = dict(meta, readout_index=idx)
        else:
            # Externally supplied/copied arrays may still be plotted, but
            # their acquisition state cannot be inferred from sim.rho.
            meta = dict(channel=ch, ppm=ppm, carrier_offset=carrier_offset, phase=phase)
        result.append(_acquisition(r, sim.spin_system, meta))
    return result


def _population_readout(sim, readouts, final, epsilon):
    """Estimate logical populations from actual Z-readout FIDs, not rho's diagonal.

    Uses a damped-line model. Not state tomography; spectator T1 exchange is
    not included in this fit, so reject poorly fitting or unresolved data.
    """
    def unavailable(reason):
        return dict(available=False, reason=reason)

    ss = sim.spin_system
    if abs(epsilon) < 1e-15:
        return unavailable('Effective-state polarization is zero.')
    if any(len(ss.channel_spins(ch)) != 1 for ch in ss.channels):
        return unavailable('Full population extraction requires individual spin-selective readouts; a channel-wide pulse cannot isolate several spins of the same species.')
    if len(readouts) != ss.n or {a['channel'] for a in readouts} != set(ss.channels):
        return unavailable('Acquire all nuclear channels with excite=True.')
    if any(not a['meta'].get('excite') for a in readouts):
        return unavailable('Use excite=True to encode longitudinal populations in the NMR signal.')

    equations, differences, residuals, fitted = [], [], [], []
    for a in readouts:
        idx = a['meta'].get('readout_index')
        if idx is None:
            return unavailable('The acquisition state is unknown.')
        record = sim.readout_history[idx]
        source = record.get('source_rho')
        if source is None or not np.array_equal(source, final):
            return unavailable('The acquisitions must all originate from the displayed circuit output.')
        if record.get('epsilon') != epsilon:
            return unavailable('The acquisitions use a different reference polarization.')

        groups = a['transitions']
        if groups is None or any(len(g['members']) != 1 for g in groups):
            return unavailable('Coincident transitions cannot be assigned individually.')
        spin = int(ss.channel_spins(a['channel'])[0])
        freqs = np.array([g['hz'] for g in groups])
        if np.any(freqs < -a['sw']) or np.any(freqs >= a['sw']):
            return unavailable('Transitions lie outside the acquisition bandwidth.')

        mode = a['meta'].get('evolution_mode', ss.evolution_mode)
        r2 = 0 if mode == 'unitary' else 1/ss.T2[spin]
        resolution = max(a['resolution'], r2/np.pi)
        if len(freqs) > 1 and np.min(np.diff(freqs)) < resolution:
            return unavailable('The transitions are not sufficiently resolved for population extraction.')

        t = np.asarray(a['times'])
        signal = np.asarray(a['fid']['re']) + 1j*np.asarray(a['fid']['im'])
        # Fit the calibrated complex single-quantum line amplitudes to the FID.
        design = np.exp(t[:,None] * (2j*np.pi*freqs[None,:] - r2))
        coefficients, _, rank, singular = np.linalg.lstsq(design, signal, rcond=None)
        if rank != len(freqs) or singular[-1] <= 0 or singular[0]/singular[-1] > 100:
            return unavailable('The FID does not distinguish the transition amplitudes reliably.')
        error = float(np.linalg.norm(design @ coefficients - signal) /
                      max(np.linalg.norm(signal), 1e-12))
        if error > .03:
            return unavailable('The damped-line fit is inadequate for this data; spectator T1 dynamics may affect the readout.')
        residuals.append(error)

        for g, coefficient in zip(groups, coefficients):
            tr = g['members'][0]
            row = np.zeros(ss.dim)
            row[int(tr['a'], 2)] = 1
            row[int(tr['b'], 2)] = -1
            delta = float(2*coefficient.real/epsilon)
            equations.append(row)
            differences.append(delta)
            fitted.append((g, delta))

    # Population differences constrain all edges of the computational-basis
    # hypercube; the trace supplies the last (normalization) equation.
    A = np.vstack([*equations, np.ones(ss.dim)])
    y = np.array([*differences, 1.])
    estimate, _, rank, _ = np.linalg.lstsq(A, y, rcond=None)
    edge_error = float(np.max(np.abs(A @ estimate - y)))
    if rank != ss.dim or edge_error > .05:
        return unavailable('The measured population differences are not mutually consistent.')
    # Do not clip or renormalize an unphysical reconstruction.
    valid = bool(np.all(estimate >= -1e-8) and np.all(estimate <= 1+1e-8))
    for g, delta in fitted:
        g['population_difference_estimate'] = delta
    return dict(available=True, populations=estimate.tolist(), valid=valid,
                fit_error=max(residuals, default=0.), edge_error=edge_error)


def _capture(sim,readout,ppm,carrier_offset,phase,rho,channel,shots,seed):
    ss=sim.spin_system; eps=float(sim.epsilon); n=ss.n
    initial=sim.initial_rho.copy(); actual=initial; ideal=initial.copy(); ops=[]
    for op in sim.operation_history:
        after=op['rho_after']; local=None
        if op['kind']=='gate':
            u=_ideal(op,n); local=_compare(after,u@actual@u.conj().T,eps)
            if ideal is not None: ideal=u@ideal@u.conj().T
        else: ideal=None  # No logical target for arbitrary RF/delays/replay.
        cum=None if ideal is None else _compare(after,ideal,eps)
        ops.append(dict(**{k:v for k,v in op.items() if k not in ('rho_after','runtime')},local=local,cumulative=cum,
                        snapshot=_snapshot(after,eps,n,shots,seed),ideal=None if ideal is None else _snapshot(ideal,eps,n,shots,seed)))
        actual=after
    final=sim.rho if rho is None else np.asarray(rho,dtype=complex)
    if final.shape!=(ss.dim,ss.dim): raise ValueError('Snapshot shape mismatch')
    consistent=np.array_equal(actual,sim.rho)
    ideal_final=ideal if consistent and rho is None else None
    terms={'H_lab':hamiltonian.laboratory(ss),'H_zeeman':hamiltonian.zeeman(ss),'H_cs':hamiltonian.chemical_shift(ss),'H_J':hamiltonian.coupling(ss),'H_internal':hamiltonian.internal(ss)}
    branches=[dict(name='Main sequence',events=[_event(e) for e in sim.history])]
    prep=sim.preparation_history
    branches += [dict(name=f'Preparation experiment {i+1}',events=[_event(e) for e in b]) for i,b in enumerate(prep.get('experiments',[]))]
    if prep.get('basis_rotation'): branches.append(dict(name='Preparation basis rotation',events=[_event(e) for e in prep['basis_rotation']]))
    readouts = _readouts(sim,readout,ppm,carrier_offset,phase,channel)
    for a in readouts:
        idx = a['meta'].get('readout_index')
        if idx is not None:
            pulses = sim.readout_history[idx].get('readout_pulses', [])
            if pulses:
                branches.append(dict(name=f"{a['channel']} readout",events=[_event(e) for e in pulses]))
    measured = _population_readout(sim, readouts, final, eps)
    return dict(system=dict(n=n,dimension=ss.dim,B0=ss.B0,temperature=ss.temperature,channels=ss.channels,
                spins=[dict(species=str(ss.nucleus_species[i]),shift=ss.chemical_shifts[i],T1=ss.T1[i],T2=ss.T2[i],offset=ss.offset(i)/(2*np.pi),reference=ss.reference_frequency[i]) for i in range(n)],
                couplings=[[ss.get_coupling(i,j) for j in range(n)] for i in range(n)]),
        epsilon=eps,shots=shots,seed=seed,experiment=dict(evolution_mode=ss.evolution_mode,gate_count=len(sim.gate_history),physical_duration=sim.duration,pulse_count=sim.pulse_count,delay_count=sim.delay_count),initial=_snapshot(initial,eps,n,shots,seed),final=_snapshot(final,eps,n,shots,seed),
        final_is_override=rho is not None,operations=ops,branches=branches,readouts=readouts,population_readout=measured,
        hamiltonians={k:_complex(v) for k,v in terms.items()},energy_levels=(np.linalg.eigvalsh(terms['H_internal'])/(2*np.pi)).tolist(),
        final_accuracy=None if ideal_final is None else _compare(sim.rho,ideal_final,eps),
        consistent=consistent)


def dashboard(sim,readout=None,*,ppm=False,carrier_offset=0,phase=0,rho=None,channel=None,benchmark=False,shots=1024,seed=42,filename='nmr_workbench.html',open_browser=True):
    """Render full readouts; shots are synthetic basis measurements, not NMR transients.

    The legacy benchmark keyword is accepted but ignored: no replay is performed.
    Readout metadata is associated with the actual returned acquisition arrays.
    If readout is omitted, the latest recorded acquisition for each channel is used.
    """
    if not isinstance(shots,(int,np.integer)) or isinstance(shots,bool) or shots < 1:
        raise ValueError('shots must be a positive integer')
    data=_capture(sim,readout,ppm,carrier_offset,phase,rho,channel,int(shots),seed)
    payload=json.dumps(data,default=_json_value,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    template=Path(__file__).with_name('workbench.html').read_text(encoding='utf-8')
    path=Path(filename).expanduser().resolve(); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(template.replace('__NMR_PAYLOAD__',payload,1),encoding='utf-8')
    if open_browser: webbrowser.open(path.as_uri())
    return path
