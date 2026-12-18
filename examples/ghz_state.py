"""Three-channel GHZ circuit with coherence decoding (pure-state diagnostic)."""
import numpy as np
import src as nmr
from ._common import show, three_channels, ket, check_fidelity


def main():
    sim = nmr.Simulator(three_channels(), 'pure', '000')
    sim.H(2)
    sim.CX(2, 0)
    sim.CX(2, 1)
    check_fidelity(sim, (ket(3, 0)+ket(3, 7))/np.sqrt(2), .95)

    # Reverse the entangling gates only: |GHZ> -> |00+>.
    sim.CX(2, 1)
    sim.CX(2, 0)
    readout = sim.readout(500, 2048, 2, channel='F19')
    print(f'Decoded fluorine FID: {readout[1][0].real:.5f} (ideal 0.5)')
    assert readout[1][0].real > .45
    show('ghz_state', sim, {'F19': readout})


if __name__ == '__main__':
    main()
