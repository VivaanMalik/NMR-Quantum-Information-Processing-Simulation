"""Homonuclear J-coupling: two resolved proton doublets."""
import numpy as np
from scipy.signal import find_peaks
import src as nmr
from ._common import show


def main():
    ss = nmr.SpinSystem('H1', 9.4, [6.2, 7.1], 2, 1,
                        evolution_mode='exponential')
    J = 7
    ss.add_coupling(0, 1, J)
    sim = nmr.Simulator(ss)
    sim.RY(np.pi/2)
    readout = sim.readout(500, 4096, 2)
    _, _, f, spec = readout
    mag = abs(spec)
    peaks, _ = find_peaks(mag, height=.2*mag.max(), prominence=.08*mag.max())
    measured = np.sort(f[peaks])
    expected = np.sort([ss.offset(i)/(2*np.pi)+d
                        for i in range(2) for d in (-J/2, J/2)])
    print('Observed transition frequencies (Hz):', measured)
    assert len(measured) == 4 and np.max(abs(measured-expected)) < .4
    show('j_spectroscopy', sim, readout)


if __name__ == '__main__':
    main()
