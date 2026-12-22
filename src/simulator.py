import numpy as np
from copy import copy
from . import system, state, pulses, gates, hamiltonian, spectroscopy, tomography, sequence

class INITIALIZATION_MODE:
    THERMAL = "thermal"
    PSEUDO_PURE = "pps"

class Simulator:
    def __init__(
        self, spin_system, initialization="thermal", bitstring=None, *, gate_amplitude, sample_length=0.01, spatial_points=None,
        gradient_strength=0.3, gradient_duration=0.002, field_inhomogeneity=0.0, rf_inhomogeneity=0.0, receiver_noise=0.0, seed=None,
        history=None
    ):
        self.spin_system = spin_system
        self.gate_amplitude = system.handle_scalar_parameter(gate_amplitude, spin_system.n).astype(float)

        if not np.all(np.isfinite(self.gate_amplitude)) or np.any(self.gate_amplitude <= 0):
            raise ValueError("Gate amplitudes must be finite and positive")
        if not np.isfinite(gradient_strength) or not np.isfinite(gradient_duration) or gradient_duration < 0:
            raise ValueError("Invalid gradient parameters")

        self.gradient_strength = gradient_strength
        self.gradient_duration = gradient_duration

        self.field_inhomogeneity = field_inhomogeneity
        self.rf_inhomogeneity = rf_inhomogeneity

        self.receiver_noise = receiver_noise
        self.rng = np.random.default_rng(seed)

        if not 0 <= rf_inhomogeneity < 2:
            raise ValueError("Invalid RF inhomogeneity")

        if not np.isfinite(sample_length) or sample_length <= 0:
            raise ValueError("Invalid sample length")
        if spatial_points is not None:
            if not isinstance(spatial_points, (int, np.integer)) or isinstance(spatial_points, (bool, np.bool_)) or spatial_points <= 0:
                raise ValueError("Invalid spatial point count")
        if not np.isfinite(field_inhomogeneity) or field_inhomogeneity < 0:
            raise ValueError("Invalid field inhomogeneity")
        if not np.isfinite(receiver_noise) or receiver_noise < 0:
            raise ValueError("Invalid receiver noise")

        if spatial_points is None:
            phase_span = (abs(gradient_strength) * gradient_duration * sample_length * np.sum(np.abs(spin_system.gamma)))
            spatial_points = max(101, int(np.ceil(phase_span / (np.pi/2))))

        self.positions = ((np.arange(spatial_points) + 0.5)/spatial_points - 0.5) * sample_length
        self.spatial_systems = []

        for z in self.positions:
            ss = copy(self.spin_system)
            ss.field_offset += field_inhomogeneity * z/sample_length
            ss.rf_scale *= 1 + rf_inhomogeneity * z/sample_length
            self.spatial_systems.append(ss)

        self.history = sequence.create_history(history)
        self.reset(initialization, bitstring)

    def reset(self, initialization="thermal", bitstring=None):
        if initialization not in ("thermal", "pps"):
            raise ValueError("Unknown initialization mode")

        self.rhos = state.thermal_ensemble(self.spatial_systems)

        self.time = 0.0
        self.epsilon = None

        sequence.clear(self.history)

        if sequence.enabled(self.history, "state"):
            sequence.record(self.history, "state", time=self.time, operation="thermal", rho=self.rho.copy())

        if initialization == "pps":
            self.prepare(bitstring)

    def prepare(self, bitstring=None, tol=0.03, max_pulses=60):
        if bitstring is None:
            bitstring = "0"*self.spin_system.n
        if not isinstance(bitstring, str) or len(bitstring) != self.spin_system.n or set(bitstring)-{"0", "1"}:
            raise ValueError("Invalid basis bitstring")
        if not np.isfinite(tol) or tol <= 0:
            raise ValueError("PPS tolerance must be finite and positive")
        if not isinstance(max_pulses, (int, np.integer)) or isinstance(max_pulses, (bool, np.bool_)) or max_pulses < 0:
            raise ValueError("max_pulses must be a nonnegative integer")
        
        self.reset()

        prep_history = sequence.create_history({key: sequence.enabled(self.history, key) for key in sequence.HISTORY_TYPES})

        self.rhos, self.time = state.prepare(
            self.rhos,
            self.spin_system,
            self.positions,
            self.gate_amplitude,
            self.time,
            self.gradient_strength,
            self.gradient_duration,
            bitstring=bitstring,
            tol=tol,
            max_pulses=max_pulses,
            spatial_systems=self.spatial_systems,
            history=prep_history
        )

        for key in sequence.HISTORY_TYPES:
            if sequence.enabled(self.history, key):
                self.history[key].extend(prep_history[key])

        self.epsilon = state.polarization(self.rho, int(bitstring, 2))

    def apply_pulse(self, target, amplitude, duration, phase=0, carrier_offset=0):
        self.rhos = pulses.apply_ensemble(self.rhos, self.spatial_systems, pulses.apply_pulse, target, amplitude, duration, self.time, phase, carrier_offset )
        sequence.record_operation(self.history, self.spin_system, self.spatial_systems, self.positions, "rf", self.time, duration, target=target, amplitude=amplitude, phase=phase, carrier_offset=carrier_offset)
        self.time += duration
        sequence.record_state(self.history, "rf", self.time, self.rhos)

    def rotation_pulse(self, target, angle, amplitude, phase=0, carrier_offset=0):
        if angle == 0:
            return
        self.rhos = pulses.apply_ensemble(self.rhos, self.spatial_systems, pulses.rotation_pulse, target, angle, amplitude, self.time, phase, carrier_offset)
        duration = abs(angle)/(2*np.pi*amplitude)
        sequence.record_operation(self.history, self.spin_system, self.spatial_systems, self.positions, "rf", self.time, duration, target=target, angle=angle, amplitude=amplitude, phase=phase + np.pi if angle < 0 else phase, carrier_offset=carrier_offset)
        self.time += duration
        sequence.record_state(self.history, "rf", self.time, self.rhos)

    def delay(self, duration):
        self.rhos = pulses.apply_ensemble(self.rhos, self.spatial_systems, pulses.apply_delay, duration, rf=False)
        sequence.record_operation(self.history, self.spin_system, self.spatial_systems, self.positions, "delay", self.time, duration)
        self.time += duration
        sequence.record_state(self.history, "delay", self.time, self.rhos)

    def gradient(self, strength, duration):
        self.rhos = np.array([
            pulses.gradient(rho, ss, strength, duration, z)
            for rho, ss, z in zip(self.rhos, self.spatial_systems, self.positions)
        ])
        sequence.record_operation(self.history, self.spin_system, self.spatial_systems, self.positions, "gradient", self.time, duration, strength=strength)
        self.time += duration
        sequence.record_state(self.history, "gradient", self.time, self.rhos)

    # GAtes
    def _apply_gate(self, gate, *args):
        start = self.time
        pulse_start = (len(self.history["pulse"]) if sequence.enabled(self.history, "pulse") else None)

        self.rhos, self.time = sequence.apply_gate_ensemble(gate, self.rhos, self.spin_system, self.spatial_systems, self.positions, args, self.gate_amplitude, self.time, self.history)

        if sequence.enabled(self.history, "gate"):
            pulse_end = (len(self.history["pulse"]) if pulse_start is not None else None)
            sequence.record(self.history, "gate", name=gate.__name__.upper(), args=args, start=start, end=self.time, duration=self.time - start, pulse_start=pulse_start, pulse_end=pulse_end)

    # 1 qubit rotations
    def RX(self, angle, target):
        self._apply_gate(gates.Rx, angle, target)

    def RY(self, angle, target):
        self._apply_gate(gates.Ry, angle, target)

    def RZ(self, angle, target):
        self._apply_gate(gates.Rz, angle, target)

    # 1 qubit gates
    def X(self, target):
        self._apply_gate(gates.X, target)

    def Y(self, target):
        self._apply_gate(gates.Y, target)

    def Z(self, target):
        self._apply_gate(gates.Z, target)

    def H(self, target):
        self._apply_gate(gates.H, target)

    def S(self, target):
        self._apply_gate(gates.S, target)

    def T(self, target):
        self._apply_gate(gates.T, target)

    # 2 qubit gates
    def CX(self, control, target):
        self._apply_gate(gates.CX, control, target)

    def CZ(self, control, target):
        self._apply_gate(gates.CZ, control, target)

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

    def tomography(self, spectral_width, time_domain_points):
        if not np.isfinite(spectral_width) or spectral_width <= 0:
            raise ValueError("Spectral width must be finite and positive")
        if not isinstance(time_domain_points, (int, np.integer)) or isinstance(time_domain_points, (bool, np.bool_)) or time_domain_points <= 0:
            raise ValueError("Time-domain points must be a positive integer")

        args = (self.spin_system, self.gate_amplitude, self.time, spectral_width, time_domain_points)
        measurements = tomography.acquire_ensemble(self.rhos, self.spatial_systems, self.gate_amplitude, self.time, spectral_width, time_domain_points)
        matrix, reference, basis = tomography.measurement_matrix(*args, spatial_systems=self.spatial_systems)
        measurements = spectroscopy.add_receiver_noise(measurements, self.receiver_noise, self.rng)
        return tomography.reconstruct(measurements, matrix, reference, basis)

    # nmr observation & readout
    def observation_block(self, channel=None, amplitude=gates.HARD_AMPLITUDE):
        ss = self.spin_system
        channels = ss.channels if channel is None else [channel]

        if any(ch not in ss.channels for ch in channels):
            raise ValueError("Unknown channel")

        self.gradient(self.gradient_strength, self.gradient_duration)

        for ch in channels:
            target = ss.channel_spins(ch)[0]
            self.rotation_pulse(target, np.pi/2, amplitude, phase=np.pi/2, carrier_offset=-ss.offset(target)/(2*np.pi))

    def readout(self, spectral_width, time_domain_points, zero_fill=2, phase=0, carrier_offset=0, ppm=False, channel=None, *, 
                line_broadening=0.0):
        ss = self.spin_system

        if not np.isfinite(spectral_width) or spectral_width <= 0:
            raise ValueError("Spectral width must be finite and positive")
        for name, value in (("time_domain_points", time_domain_points), ("zero_fill", zero_fill)):
            if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not np.isfinite(phase) or not np.isfinite(carrier_offset):
            raise ValueError("Receiver phase and carrier offset must be finite")

        line_broadening = float(line_broadening)
        if not np.isfinite(line_broadening) or line_broadening < 0:
            raise ValueError("line_broadening must be finite and nonnegative (Hz)")

        if channel is None:
            if len(ss.channels) > 1:
                return {
                    ch: self.readout(spectral_width, time_domain_points, zero_fill, phase, carrier_offset, ppm, ch, line_broadening=line_broadening)
                    for ch in ss.channels
                }
            channel = ss.channels[0]
        if channel not in ss.channels:
            raise ValueError(f"Unknown channel: {channel}")
        
        dwell_time = 1/(2*spectral_width)
        times, fid_signal = spectroscopy.fid_ensemble(self.rhos, self.spatial_systems, dwell_time, time_domain_points, channel, carrier_offset)
        fid_signal = spectroscopy.add_receiver_noise(fid_signal, self.receiver_noise, self.rng)
        frequencies, spec, processed_fid = spectroscopy.spectrum(fid_signal, dwell_time, time_domain_points * zero_fill, phase, line_broadening=line_broadening, return_processed=True)
        if ppm:
            frequencies = spectroscopy.frequency_to_ppm(frequencies + carrier_offset, ss, channel)

        return spectroscopy.ReadoutResult(
            times=times,
            raw_fid=fid_signal,
            frequencies=frequencies,
            spectrum=spec,
            processed_fid=processed_fid,
            line_broadening=line_broadening
        )

    @property
    def rho(self):
        return self.rhos.mean(axis=0)

    @property
    def rho_eff(self):
        if self.epsilon is None:
            raise ValueError("No PPS reference polarization established")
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

    @property
    def duration(self):
        return self.time