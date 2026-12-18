import numpy as np
from time import perf_counter
from . import state, pulses, gates, spectroscopy, hamiltonian

class INITIALIZATION_MODE:
    THERMAL = "thermal"
    PURE = "pure"
    PSEUDO_PURE = "pps"
    CUSTOM = "custom"

class Simulator:
    def __init__(self, spin_system, initialization="thermal",
                 bitstring=None, rho=None, epsilon=None):
        self.spin_system = spin_system
        self.reset(initialization, bitstring, rho, epsilon)

    def reset(self, initialization="thermal", bitstring=None,
              rho=None, epsilon=None):
        ss = self.spin_system

        if initialization == "thermal":
            new_rho = state.thermal_state(ss)
            reference = state.polarization(new_rho)

        elif initialization in ("pure", "pps"):
            if bitstring is None:
                bitstring = "0" * ss.n
            if len(bitstring) != ss.n or set(bitstring) - {"0", "1"}:
                raise ValueError("Invalid basis bitstring")
            index = int(bitstring, 2)

            if initialization == "pure":
                new_rho = state.basis_state(ss.n, index)
                reference = 1.0
            else:
                reference = (state.polarization(state.thermal_state(ss))
                             if epsilon is None else float(epsilon))
                if not -1/(ss.dim-1) <= reference <= 1:
                    raise ValueError("Unphysical PPS polarization")
                new_rho = state.pseudopure_state(ss.n, index, reference)

        elif initialization == "custom":
            new_rho = np.asarray(rho, dtype=complex)
            if new_rho.shape != (ss.dim, ss.dim):
                raise ValueError("Density matrix dimension mismatch")
            state.validate_state(new_rho)
            reference = 1.0 if epsilon is None else float(epsilon)

        else:
            raise ValueError("Unknown initialization mode")

        if not np.isfinite(reference):
            raise ValueError("Reference polarization must be finite")
        self.rho = np.array(new_rho, dtype=complex, copy=True)
        self.epsilon = reference
        self.history = []
        self.preparation_history = {}
        self.operation_history = []
        self.readout_history = []
        self.preparation_runtime = 0.0
        self.initial_rho = self.rho.copy()

    def prepare(self, bitstring=None):
        if bitstring is not None and (
            len(bitstring) != self.spin_system.n or set(bitstring) - {"0", "1"}
        ):
            raise ValueError("Invalid basis bitstring")
        self.reset()
        t0 = perf_counter()
        self.rho = state.prepare(
            self.rho, self.spin_system, bitstring, self.preparation_history
        )
        self.preparation_runtime = perf_counter() - t0
        self.initial_rho = self.rho.copy()

    def _execute(self, name, operation, *args, kind="gate"):
        if not self.operation_history and not self.readout_history:
            self.initial_rho = self.rho.copy()

        start = len(self.history)
        physical_start = self.duration
        t0 = perf_counter()

        try:
            self.rho = operation(
                self.rho, self.spin_system, *args, history=self.history
            )
        except Exception:
            del self.history[start:]
            raise

        runtime = perf_counter() - t0
        end = len(self.history)
        events = self.history[start:end]
        operation_id = len(self.operation_history)

        for event in events:
            event["gate"] = name
            event["operation_id"] = operation_id

        self.operation_history.append({
            "id": operation_id,
            "name": name,
            "kind": kind,
            "args": args,
            "evolution_mode": self.spin_system.evolution_mode,
            "runtime": runtime,
            "start": physical_start,
            "end": self.duration,
            "duration": self.duration - physical_start,
            "pulse_count": sum(e["type"] == "pulse" for e in events),
            "delay_count": sum(e["type"] == "delay" for e in events),
            "history_start": start,
            "history_end": end,
            "rho_after": self.rho.copy()
        })

    def apply_pulse(self, amplitude, duration, phase=0, carrier_offset=0, channel=None):
        self._execute("Pulse", pulses.apply_pulse, amplitude, duration,
                      phase, carrier_offset, channel, kind="pulse")

    def rotation_pulse(self, angle, amplitude, phase=0, carrier_offset=0, channel=None):
        self._execute("Rotation", pulses.rotation_pulse, angle, amplitude,
                      phase, carrier_offset, channel, kind="pulse")

    def delay(self, duration):
        self._execute("Delay", pulses.apply_delay, duration, kind="delay")

    # 1 qubit gates
    def RX(self, angle, target=None):
        self._execute("RX", gates.Rx, angle, target)

    def RY(self, angle, target=None):
        self._execute("RY", gates.Ry, angle, target)

    def RZ(self, angle, target=None):
        self._execute("RZ", gates.Rz, angle, target)

    def X(self, target):
        self._execute("X", gates.X, target)

    def Y(self, target):
        self._execute("Y", gates.Y, target)

    def Z(self, target):
        self._execute("Z", gates.Z, target)

    def H(self, target):
        self._execute("H", gates.H, target)

    def S(self, target):
        self._execute("S", gates.S, target)

    def T(self, target):
        self._execute("T", gates.T, target)

    # 2 qubit gates
    def CX(self, control, target):
        self._execute("CX", gates.CX, control, target)

    def CZ(self, control, target):
        self._execute("CZ", gates.CZ, control, target)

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
    def readout(self, spectral_width, time_domain_points, zero_fill, phase=0, carrier_offset=0, ppm=False, channel=None, excite=False):
        ss = self.spin_system
        if channel is None:
            if len(ss.channels) > 1:
                return {
                    ch: self.readout(spectral_width, time_domain_points, zero_fill, phase, carrier_offset, ppm, ch, excite)
                    for ch in ss.channels
                }

            channel = ss.channels[0]

        if channel not in ss.channels:
            raise ValueError(f"Unknown channel: {channel}")
        
        if not self.operation_history and not self.readout_history:
            self.initial_rho = self.rho.copy()

        source_rho = self.rho.copy()
        acquisition_rho = source_rho.copy()
        readout_pulses = []

        if excite:
            acquisition_rho = pulses.rotation_pulse(acquisition_rho, ss, np.pi / 2, gates.HARD_AMPLITUDE, phase=np.pi / 2, channel=channel, history=readout_pulses)
        transitions = spectroscopy.transitions(acquisition_rho, ss, channel, carrier_offset)

        t0 = perf_counter()
        dwell_time = 1 / (2 * spectral_width)

        times, fid_signal = spectroscopy.fid(acquisition_rho, ss, dwell_time, time_domain_points, channel, carrier_offset)
        fid_runtime = perf_counter() - t0

        t1 = perf_counter()
        frequencies, spec = spectroscopy.spectrum(fid_signal, dwell_time, time_domain_points*zero_fill, phase)
        fft_runtime = perf_counter() - t1

        if ppm:
            frequencies = spectroscopy.frequency_to_ppm(frequencies + carrier_offset, ss, channel)

        result = (times, fid_signal, frequencies, spec)

        self.readout_history.append({
            "channel": channel,
            "spectral_width": spectral_width,
            "time_domain_points": time_domain_points,
            "zero_fill": zero_fill,
            "phase": phase,
            "carrier_offset": carrier_offset,
            "ppm": ppm,
            "evolution_mode": ss.evolution_mode,
            "fid_runtime": fid_runtime,
            "fft_runtime": fft_runtime,
            "runtime": perf_counter() - t0,
            "operation_index": len(self.operation_history),
            "transitions": transitions,
            "result": result,
            "source_rho": source_rho,
            "rho_at_acquisition": acquisition_rho,
            "epsilon": self.epsilon,
            "excite": bool(excite),
            "readout_pulses": readout_pulses,
        })

        return result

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

    @property
    def gate_history(self):
        return [e for e in self.operation_history if e["kind"] == "gate"]

    @property
    def execution_runtime(self):
        return sum(e["runtime"] for e in self.operation_history)

    @property
    def acquisition_runtime(self):
        return sum(e["runtime"] for e in self.readout_history)

    @property
    def total_runtime(self):
        return self.preparation_runtime + self.execution_runtime + self.acquisition_runtime

    @property
    def memory_usage(self):
        # Retained NumPy array storage, not peak process memory.
        seen = set()

        def count(obj):
            if id(obj) in seen:
                return 0
            seen.add(id(obj))

            if isinstance(obj, np.ndarray):
                return obj.nbytes
            if isinstance(obj, dict):
                return sum(count(v) for v in obj.values())
            if isinstance(obj, (list, tuple)):
                return sum(count(v) for v in obj)
            return 0

        return count(vars(self)) + count(vars(self.spin_system))

    @property
    def performance(self):
        return {
            "spins": self.spin_system.n,
            "dimension": self.spin_system.dim,
            "evolution_mode": self.spin_system.evolution_mode,
            "gate_count": len(self.gate_history),
            "pulse_count": self.pulse_count,
            "delay_count": self.delay_count,
            "physical_duration": self.duration,
            "preparation_runtime": self.preparation_runtime,
            "execution_runtime": self.execution_runtime,
            "acquisition_runtime": self.acquisition_runtime,
            "total_runtime": self.total_runtime,
            "memory_bytes": self.memory_usage,
            "purity": self.purity()
        }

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
                    event.get("channel"),
                    kind="replay"
                )

            elif event["type"] == "delay":
                self._execute(
                    name, pulses.apply_delay,
                    event["duration"],
                    kind="replay"
                )

            else:
                raise ValueError("Unknown sequence operation")
