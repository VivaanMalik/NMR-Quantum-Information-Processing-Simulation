"""180-degree inversion, variable recovery delay, 90-degree readout."""
import numpy as np
import src as nmr
from ._common import show, sweep


def main():
    ss = nmr.SpinSystem('H1', 9.4, [4.7], 2, .6, evolution_mode='lindblad')
    sim = nmr.Simulator(ss)
    equilibrium = sim.bloch_vector(0, effective=False)[2, 0]/2
    delays = np.linspace(0, 10, 21)
    signal = []

    for delay in delays:
        sim.reset()
        sim.X(0)
        sim.delay(delay)
        sim.RY(np.pi/2)
        readout = sim.readout(100, 1024, 2)
        # Signed in-phase signal, not magnitude: negative after inversion.
        signal.append(readout[1][0].real/equilibrium)
        if delay in (0, 2, 10):
            show(f'inversion_recovery_{delay:g}s', sim, readout)

    theory = 1-2*np.exp(-delays/ss.T1[0])
    error = np.max(np.abs(signal-theory))
    print('Maximum normalized recovery error:', error)
    assert error < .001
    sweep('inversion_recovery', 'Recovery delay (s)', delays,
          measured_FID=signal, ideal=theory)


if __name__ == '__main__':
    main()
