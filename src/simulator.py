import numpy as np
from . import state, pulses, gates, spectroscopy

class Simulator:
    def __init__(self, spin_system):
        self.spin_system = spin_system
        self.rho = state.thermal_state(spin_system)

    def reset(self):
        self.rho = state.thermal_state(self.spin_system)

    def prepare(self, bitstring="00"):
        self.reset()
        self.rho = state.prepare(self.rho, self.spin_system, bitstring)

    def apply_pulse(self, amplitude, duration,phase=0, carrier_offset=0):
        self.rho = pulses.apply_pulse(self.rho, self.spin_system, amplitude, duration, phase, carrier_offset)

    def rotation_pulse(self, angle, amplitude, phase=0, carrier_offset=0):
        self.rho = pulses.rotation_pulse(self.rho, self.spin_system, angle, amplitude, phase, carrier_offset)

    def delay(self, duration):
        self.rho = pulses.apply_delay(self.rho, self.spin_system, duration)

    # 1 qubit gates
    def RX(self, angle, target=None):
        self.rho = gates.Rx(self.rho, self.spin_system, angle, target)

    def RY(self, angle, target=None):
        self.rho = gates.Ry(self.rho, self.spin_system, angle, target)

    def RZ(self, angle, target=None):
        self.rho = gates.Rz(self.rho, self.spin_system, angle, target)

    def X(self, target):
        self.rho = gates.X(self.rho, self.spin_system, target)

    def Y(self, target):
        self.rho = gates.Y(self.rho, self.spin_system, target)

    def Z(self, target):
        self.rho = gates.Z(self.rho, self.spin_system, target)

    def H(self, target):
        self.rho = gates.H(self.rho, self.spin_system, target)

    def S(self, target):
        self.rho = gates.S(self.rho, self.spin_system, target)

    def T(self, target):
        self.rho = gates.T(self.rho, self.spin_system, target)

    # 2 qubit gates
    def CX(self, control, target):
        self.rho = gates.CX(self.rho, self.spin_system, control, target)

    def CZ(self, control, target):
        self.rho = gates.CZ(self.rho, self.spin_system, control, target)

    # state analysis
    def expectation(self, operator):
        return state.expectation(self.rho, operator)

    def purity(self):
        return state.purity(self.rho)

    def partial_trace(self, keep):
        return state.partial_trace(self.rho, keep)

    def bloch_vector(self, target):
        return state.bloch_vector(self.rho, target)

    def probabilities(self):
        return np.diag(self.rho).real.copy()

    # nmr readout
    def fid(self, dwell_time, points):
        return spectroscopy.fid(self.rho, self.spin_system, dwell_time, points)

    def spectrum(self, dwell_time, points, n_fft=None, phase=0, ppm=False):
        _, fid_signal = self.fid(dwell_time, points)
        frequencies, spec = spectroscopy.spectrum(fid_signal, dwell_time, n_fft, phase)

        if ppm:
            frequencies = spectroscopy.frequency_to_ppm(frequencies, self.spin_system)

        return frequencies, spec