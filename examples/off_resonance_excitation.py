"""Nominal 90-degree rectangular pulses at different carrier offsets."""
import numpy as np
import src as nmr
from ._common import show


def main():
    ss = nmr.SpinSystem('H1', 9.4, [4.7], 2, .6,
                        evolution_mode='lindblad')
    amplitude = 100  # Hz
    duration = 1/(4*amplitude)
    signals = []

    for offset in (0, 100, 400):
        sim = nmr.Simulator(ss)
        sim.apply_pulse(amplitude, duration, phase=-np.pi/2,
                        carrier_offset=offset, channel='H1')
        # Acquire at the common reference, not the detuned pulse carrier.
        readout = sim.readout(500, 2048, 2)
        signal = abs(readout[1][0])
        signals.append(signal)
        print(f'Carrier offset {offset} Hz: initial FID magnitude {signal:.6e}')
        show(f'off_resonance_{offset}Hz', sim, readout)

    assert signals[0] > signals[1] > signals[2]


if __name__ == '__main__':
    main()
