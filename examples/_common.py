"""Small output helpers only; all physics stays in src."""
import csv
import os
from pathlib import Path
from html import escape
import numpy as np
import src as nmr

OUTPUT = Path(os.environ.get('NMR_EXAMPLE_OUTPUT', 'examples/results'))


def show(name, sim, readout):
    nmr.state.validate_state(sim.rho, tol=1e-7)
    acquisitions = readout.values() if isinstance(readout, dict) else [readout]
    for t, fid, f, spec in acquisitions:
        assert len(t) > 1 and len(t) == len(fid)
        assert len(f) == len(spec) and len(f) >= len(t)
        assert all(np.all(np.isfinite(a)) for a in (t, fid, f, spec))
        assert np.max(np.abs(fid)) > 1e-10, f'{name}: no detectable FID'
        assert np.max(np.abs(spec)) > 1e-12, f'{name}: no detectable spectrum'
    path = nmr.visualization.dashboard(sim, readout, filename=OUTPUT / (name+'.html'),
                                       open_browser=os.environ.get('NMR_NO_BROWSER') != '1')
    print('Dashboard:', path)


def sweep(name, x_label, x, **series):
    """Save measured simulation points as CSV and a standalone vector plot."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    x = np.asarray(x, float)
    ys = {k: np.asarray(v, float) for k,v in series.items()}
    assert all(v.shape == x.shape and np.isfinite(v).all() for v in ys.values())
    with (OUTPUT/(name+'.csv')).open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([x_label, *ys])
        writer.writerows(zip(x, *ys.values()))
    lo = min(0., min(v.min() for v in ys.values()))
    hi = max(v.max() for v in ys.values())
    if hi <= lo: hi = lo + 1
    x0,x1 = x.min(),x.max()
    def px(v): return 86+740*(v-x0)/max(x1-x0,1e-15)
    def py(v): return 348-270*(v-lo)/(hi-lo)
    text = ['<svg xmlns="http://www.w3.org/2000/svg" width="920" height="460" viewBox="0 0 920 460">',
            '<rect width="920" height="460" fill="#fff"/>',
            f'<text x="86" y="30" font-family="sans-serif" font-size="21" fill="#17233b">{escape(name.replace("_"," ").title())}</text>']
    for v in np.linspace(lo,hi,5):
        y=py(v); text += [f'<path d="M86 {y}H826" stroke="#dce3ef"/>',f'<text x="76" y="{y+4}" text-anchor="end" font-family="monospace" font-size="11">{v:.3g}</text>']
    for v in np.linspace(x0,x1,6):
        a=px(v); text.append(f'<text x="{a}" y="370" text-anchor="middle" font-family="monospace" font-size="11">{v:.3g}</text>')
    text += ['<path d="M86 78V348H826" fill="none" stroke="#334155"/>', f'<text x="456" y="399" text-anchor="middle" font-family="sans-serif" font-size="14">{escape(x_label)}</text>']
    for i,(k,v) in enumerate(ys.items()):
        c=['#2563eb','#e11d48','#0d9488','#9333ea','#ea580c'][i%5]
        pts=' '.join(f'{px(a):.3f},{py(b):.3f}' for a,b in zip(x,v))
        text.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="2.2"/>')
        text.append(f'<text x="{86+(i%3)*275}" y="{425+(i//3)*18}" fill="{c}" font-family="sans-serif" font-size="12">{escape(k.replace("_"," "))}</text>')
    text.append('</svg>')
    (OUTPUT/(name+'.svg')).write_text('\n'.join(text),encoding='utf-8')
    print('Sweep:', OUTPUT/(name+'.csv'))


def pair(mode='exponential', J=150, T1=2, T2=.6):
    ss=nmr.SpinSystem(['H1','C13'],9.4,[6.2,120],T1,T2,evolution_mode=mode)
    ss.add_coupling(0,1,J)
    return ss


def three_channels(mode='exponential'):
    # Illustrative three-species weakly coupled system, not a fitted molecule.
    ss=nmr.SpinSystem(['H1','C13','F19'],9.4,[6.2,120,-100],2,.6,evolution_mode=mode)
    for i,j,J in [(0,1,150),(0,2,130),(1,2,120)]: ss.add_coupling(i,j,J)
    return ss


def fidelity(rho, psi):
    psi=np.asarray(psi,complex)
    return float(np.vdot(psi,rho@psi).real)


def check_fidelity(sim, psi, minimum=.9):
    f=fidelity(sim.rho,psi)
    print(f'State fidelity: {f:.6f}')
    assert f>=minimum, (f, minimum)
    return f


def ket(n,index):
    return np.eye(2**n,dtype=complex)[:,index]


