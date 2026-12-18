"""Measure homogeneous T2 from the acquired FID and spectral linewidth."""
import numpy as np
import src as nmr
from ._common import show, sweep


def main():
    ss = nmr.SpinSystem('H1', 9.4, [4.7], 2, .6, evolution_mode='lindblad')
    sim = nmr.Simulator(ss)
    sim.RY(np.pi/2)
    readout = sim.readout(100, 2048, 8)
    times, fid, frequencies, spectrum = readout
    measured = np.abs(fid)/abs(fid[0])
    ideal = np.exp(-times/ss.T2[0])
    assert np.max(np.abs(measured-ideal)) < .001
    # Absorptive Lorentzian FWHM, interpolated at half maximum.
    line = spectrum.real
    center = np.argmax(line)
    right = np.where(line[center:] < line[center]/2)[0][0]+center
    halfwidth = np.interp(line[center]/2, line[right-1:right+1][::-1],
                          frequencies[right-1:right+1][::-1])
    linewidth = 2*(halfwidth-frequencies[center])
    expected = 1/(np.pi*ss.T2[0])
    print(f'FWHM: {linewidth:.4f} Hz (theory {expected:.4f} Hz)')
    assert abs(linewidth-expected) < .04
    show('t2_relaxation', sim, readout)
    sweep('t2_decay', 'Acquisition time (s)', times,
          measured_FID=measured, ideal=ideal)


if __name__ == '__main__':
    main()
