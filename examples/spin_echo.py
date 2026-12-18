"""Hahn echo: refocus chemical-shift evolution; intrinsic T2 remains active."""
import numpy as np
import src as nmr
from ._common import show


def main():
    ss = nmr.SpinSystem('H1', 9.4, [6.2, 6.6], 2, .6,
                        evolution_mode='lindblad')
    tau = .004
    control = nmr.Simulator(ss)
    control.RY(np.pi/2)
    initial = control.bloch_vector(0, effective=False)[0, 0]
    control.delay(2*tau)
    show('spin_echo_without_refocusing', control, control.readout(500, 2048, 2))

    echo = nmr.Simulator(ss)
    echo.RY(np.pi/2)
    echo.delay(tau)
    echo.RX(np.pi)  # Nonselective refocusing.
    echo.delay(tau)
    readout = echo.readout(500, 2048, 2)
    recovery = echo.bloch_vector(0, effective=False)[0, 0]/initial
    expected = np.exp(-2*tau/ss.T2[0])
    print(f'Refocused transverse magnetization: {recovery:.5f} (expected {expected:.5f})')
    assert abs(recovery-expected) < .01
    show('spin_echo_refocused', echo, readout)


if __name__ == '__main__':
    main()
