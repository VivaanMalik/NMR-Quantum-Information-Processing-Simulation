"""Coherent teleportation with RF gate corrections and receiver NMR readout.
No mid-circuit measurement or classical feed-forward.
"""
import numpy as np
import src as nmr
from ._common import show, three_channels, fidelity


def main():
    theta, phi = .8, .4
    psi = np.array([np.cos(theta/2), np.exp(1j*phi)*np.sin(theta/2)])
    sim = nmr.Simulator(three_channels(), 'pure', '000')
    sim.RY(theta, 0)
    sim.RZ(phi, 0)
    sim.H(1)
    sim.CX(1, 2)
    sim.CX(0, 1)
    sim.H(0)
    sim.CX(1, 2)
    sim.CZ(0, 2)

    recovered = sim.partial_trace([2], effective=False)
    overlap = fidelity(recovered, psi)
    print(f'Receiver state fidelity: {overlap:.6f}')
    assert overlap > .95

    # The transferred state has nonzero X and Y components.
    # Acquire only the receiver (fluorine) channel.
    readout = sim.readout(500, 2048, 2, channel='F19')
    expected = np.conj(psi[0])*psi[1]
    print(f'Receiver FID: {readout[1][0]:.5f} (ideal {expected:.5f})')
    assert abs(readout[1][0]-expected) < .04
    show('coherent_teleportation', sim, {'F19': readout})


if __name__ == '__main__':
    main()
