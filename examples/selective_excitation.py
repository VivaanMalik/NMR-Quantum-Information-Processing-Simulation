"""Two resolved protons; excite each separately with a selective 90-degree pulse."""
import numpy as np
import src as nmr
from ._common import show


def main():
    ss = nmr.SpinSystem('H1', 9.4, [6.2, 8.2], 2, .6,
                        evolution_mode='lindblad')
    # Uncoupled spins isolate the selectivity of the pulse sequence.
    for target in (0, 1):
        sim = nmr.Simulator(ss)
        sim.RY(np.pi/2, target)
        readout = sim.readout(1000, 4096, 2, ppm=True)

        ppm, spec = readout[2:]
        peaks = [np.max(np.abs(spec[np.abs(ppm-shift) < .15]))
                 for shift in ss.chemical_shifts]
        ratio = peaks[1-target] / peaks[target]
        print(f'Spin {target}: unwanted/desired peak = {ratio:.4f}')
        assert ratio < .1
        show(f'selective_excitation_spin_{target}', sim, readout)


if __name__ == '__main__':
    main()
