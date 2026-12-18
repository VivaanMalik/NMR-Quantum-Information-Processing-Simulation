"""Bell-state preparation from physical PPS with coherence decoding."""
import numpy as np
import src as nmr
from ._common import show, pair


def main():
    sim = nmr.Simulator(pair('lindblad'))
    sim.prepare('00')
    sim.H(0)
    sim.CX(0, 1)
    psi = np.array([1, 0, 0, 1])/np.sqrt(2)
    overlap = np.vdot(psi, sim.rho_eff@psi).real
    print(f'Effective Bell-state overlap: {overlap:.6f} (not physical entanglement)')
    assert overlap > .95

    # Undo only the CX: |Phi+> -> |+0>, converting Bell coherence
    # into observable proton single-quantum magnetization.
    # The Bell state itself remains available in the operation history.
    sim.CX(0, 1)
    readout = sim.readout(500, 2048, 2, channel='H1')
    signal = readout[1][0].real/sim.epsilon
    print(f'Decoded FID / epsilon: {signal:.5f} (ideal 0.5)')
    assert signal > .45
    show('bell_state', sim, {'H1': readout})


if __name__ == '__main__':
    main()
