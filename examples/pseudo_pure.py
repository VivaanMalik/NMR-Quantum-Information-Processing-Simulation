"""Compare thermal and physically prepared pseudo-pure spectra."""
import numpy as np
import src as nmr
from ._common import show, pair


def main():
    ss = pair('lindblad')
    thermal = nmr.Simulator(ss)
    pps = nmr.Simulator(ss)
    pps.prepare('00')

    direct = nmr.Simulator(ss, 'pps', '00')
    error = np.linalg.norm(pps.rho_eff - direct.rho_eff)
    print('Effective PPS preparation error:', error)
    assert error < .04 and len(pps.preparation_history['experiments']) == 3

    for name, sim in [('thermal', thermal), ('pps', pps)]:
        sim.RY(np.pi/2)
        readout = {c: sim.readout(500, 2048, 2, ppm=True, channel=c)
                   for c in ss.channels}
        show('pseudo_pure_' + name, sim, readout)


if __name__ == '__main__':
    main()
