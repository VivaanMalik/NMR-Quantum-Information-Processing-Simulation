"""Single-qubit gates, controlled X and controlled Z with NMR detection."""
import numpy as np
import src as nmr
from ._common import show, pair, check_fidelity


def main():
    ss = nmr.SpinSystem('H1', 9.4, [4.7], 2, .6, evolution_mode='lindblad')
    sim = nmr.Simulator(ss, 'pure', '0')
    sim.H(0)
    sim.S(0)
    check_fidelity(sim, np.array([1, 1j])/np.sqrt(2), .999)
    # Already transverse: no additional readout pulse needed.
    show('gates_single_qubit', sim, sim.readout(100, 1024, 2))

    sim = nmr.Simulator(pair('lindblad'), 'pure', '10')
    sim.CX(0, 1)
    check_fidelity(sim, [0, 0, 0, 1], .98)
    sim.RY(np.pi/2, 1)  # Convert target population to observable magnetization.
    show('gates_controlled_x', sim, {'C13': sim.readout(500, 1024, 2, channel='C13')})

    sim.reset('pure', '00')
    sim.H(0)
    sim.H(1)
    sim.CZ(0, 1)
    check_fidelity(sim, np.array([1, 1, 1, -1])/2, .98)
    # Conditional coherences yield an antiphase doublet, even if s(0) cancels.
    show('gates_controlled_z', sim, {'C13': sim.readout(500, 1024, 2, channel='C13')})


if __name__ == '__main__':
    main()
