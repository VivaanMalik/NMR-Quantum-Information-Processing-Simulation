import numpy as np
from . import state, pulses, gates, spectroscopy, hamiltonian

class Simulator:
    def __init__(self, spin_system):
        self.spin_system = spin_system
        self.reset()

    def reset(self):
        self.rho = state.thermal_state(self.spin_system)
        self.epsilon = state.polarization(self.rho)
        self.history = []
        self.preparation_history = {}

    def prepare(self, bitstring=None):
        self.reset()
        self.rho = state.prepare(self.rho, self.spin_system, bitstring, self.preparation_history)
        

    def apply_pulse(self, amplitude, duration,phase=0, carrier_offset=0, channel=None):
        self._execute("Pulse", pulses.apply_pulse, amplitude, duration, phase, carrier_offset, channel)
        
    def rotation_pulse(self, angle, amplitude, phase=0, carrier_offset=0, channel=None):
        self._execute("Rotation", pulses.rotation_pulse, angle, amplitude, phase, carrier_offset, channel)

    def _execute(self, name, operation, *args):
        start = len(self.history)
        self.rho = operation(self.rho, self.spin_system, *args, history=self.history)
        for event in self.history[start:]:
            event["gate"] = name

    def delay(self, duration):
        self.rho = pulses.apply_delay(self.rho, self.spin_system, duration, history=self.history)

    # 1 qubit gates
    def RX(self, angle, target=None):
        self.rho = gates.Rx(self.rho, self.spin_system, angle, target, self.history)

    def RY(self, angle, target=None):
        self.rho = gates.Ry(self.rho, self.spin_system, angle, target, self.history)

    def RZ(self, angle, target=None):
        self.rho = gates.Rz(self.rho, self.spin_system, angle, target, self.history)

    def X(self, target):
        self.rho = gates.X(self.rho, self.spin_system, target, self.history)

    def Y(self, target):
        self.rho = gates.Y(self.rho, self.spin_system, target, self.history)

    def Z(self, target):
        self.rho = gates.Z(self.rho, self.spin_system, target, self.history)

    def H(self, target):
        self.rho = gates.H(self.rho, self.spin_system, target, self.history)

    def S(self, target):
        self.rho = gates.S(self.rho, self.spin_system, target, self.history)

    def T(self, target):
        self.rho = gates.T(self.rho, self.spin_system, target, self.history)

    # 2 qubit gates
    def CX(self, control, target):
        self.rho = gates.CX(self.rho, self.spin_system, control, target, self.history)

    def CZ(self, control, target):
        self.rho = gates.CZ(self.rho, self.spin_system, control, target, self.history)

    # state analysis
    def expectation(self, operator, effective=True):
        rho = self.rho_eff if effective else self.rho
        return state.expectation(rho, operator)

    def purity(self, effective=False):
        rho = self.rho_eff if effective else self.rho
        return state.purity(rho)

    def partial_trace(self, keep, effective=True):
        rho = self.rho_eff if effective else self.rho
        return state.partial_trace(rho, keep)

    def bloch_vector(self, target, effective=True):
        rho = self.rho_eff if effective else self.rho
        return state.bloch_vector(rho, target)

    def probabilities(self, effective=True):
        rho = self.rho_eff if effective else self.rho
        return np.diag(rho).real.copy()

    # nmr readout
    def readout(self, spectral_width, time_domain_points, zero_fill, phase=0, carrier_offset=0, ppm=False, channel=None):
        ss = self.spin_system
        if channel is None:
            if len(ss.channels) != 1:
                raise ValueError("Specify a detection channel")

            channel = ss.channels[0]

        if channel not in ss.channels:
            raise ValueError(f"Unknown channel: {channel}")
        
        dwell_time = 1 / (2 * spectral_width)
        times, fid_signal = spectroscopy.fid(self.rho, ss, dwell_time, time_domain_points, channel, carrier_offset)
        frequencies, spec = spectroscopy.spectrum(fid_signal, dwell_time, time_domain_points*zero_fill, phase)

        if ppm:
            frequencies = spectroscopy.frequency_to_ppm(frequencies + carrier_offset, ss, channel)

        return times, fid_signal, frequencies, spec

    @property
    def rho_eff(self):
        return state.effective_state(self.rho, self.epsilon)

    # hamiltonians for inspection
    @property
    def H_lab(self):
        return hamiltonian.laboratory(self.spin_system)

    @property
    def H_zeeman(self):
        return hamiltonian.zeeman(self.spin_system)

    @property
    def H_cs(self):
        return hamiltonian.chemical_shift(self.spin_system)

    @property
    def H_J(self):
        return hamiltonian.coupling(self.spin_system)

    @property
    def H_internal(self):
        return hamiltonian.internal(self.spin_system)

    # history stuff
    @property
    def duration(self):
        return self.history[-1]["end"] if self.history else 0

    @property
    def pulse_count(self):
        return sum(event["type"] == "pulse" for event in self.history)

    @property
    def delay_count(self):
        return sum(event["type"] == "delay" for event in self.history)

    # history replay
    def replay(self, history):
        for event in list(history):

            name = event.get("gate", event["type"])

            if event["type"] == "pulse":
                self._execute(
                    name, pulses.apply_pulse,
                    event["amplitude"],
                    event["duration"],
                    event["phase"],
                    event["carrier_offset"],
                    event.get("channel")
                )

            elif event["type"] == "delay":
                self._execute(
                    name, pulses.apply_delay,
                    event["duration"]
                )

            else:
                raise ValueError("Unknown sequence operation")