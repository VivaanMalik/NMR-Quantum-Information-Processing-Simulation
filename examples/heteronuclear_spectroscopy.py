"""Acquire independent proton and carbon spectra of a coupled H-C pair."""
import numpy as np
import src as nmr
from ._common import show, pair


def main():
    ss = pair('exponential', J=150)
    sim = nmr.Simulator(ss)
    sim.RY(np.pi/2, 0)
    sim.RY(np.pi/2, 1)

    readout = {}
    for channel in ss.channels:
        r = sim.readout(500, 2048, 2, channel=channel)
        f, mag = r[2], abs(r[3])
        split = f[f>0][np.argmax(mag[f>0])] - f[f<0][np.argmax(mag[f<0])]
        print(f'{channel}: J splitting = {split:.3f} Hz')
        assert abs(split-150) < .5
        readout[channel] = r
    show('heteronuclear_spectroscopy', sim, readout)


if __name__ == '__main__':
    main()
