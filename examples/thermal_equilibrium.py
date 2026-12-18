"""Thermal equilibrium followed by a 90-degree excitation."""
import numpy as np
import src as nmr
from ._common import show


def main():
    ss = nmr.SpinSystem('H1', 9.4, [4.7], 2, .6, evolution_mode='lindblad')
    sim = nmr.Simulator(ss)
    print('Thermal populations:', sim.probabilities(effective=False))
    print('Polarization:', sim.epsilon)
    assert np.allclose(sim.rho, nmr.state.thermal_state(ss))
    mz = sim.bloch_vector(0, effective=False)[2, 0]

    sim.RY(np.pi/2)
    readout = sim.readout(100, 1024, 2, ppm=True)
    assert np.isclose(readout[1][0].real, mz/2, rtol=.001)
    show('thermal_equilibrium', sim, readout)


if __name__ == '__main__':
    main()
