import numpy as np
from . import pulses

PI = np.pi
PIBY2 = PI/2
PIBY4 = PIBY2/2

HARD_AMPLITUDE = 50000

def rotate(rho, spin_system, angle, phase, target, amplitudes, time, trace=None):
    if angle == 0:
        return rho, time

    amplitude = amplitudes[target]
    duration = abs(angle)/(2*PI*amplitude)

    rho = pulses.rotation_pulse(rho, spin_system, target, angle, amplitude, time, phase)

    if trace is not None:
        trace("rf", time, duration, rho, target=target, angle=angle, amplitude=amplitude, phase=phase + PI if angle < 0 else phase, carrier_offset=0)

    return rho, time + duration

def Rx(rho, spin_system, angle, target, amplitudes, time, trace=None):
    return rotate(rho, spin_system, angle, 0, target, amplitudes, time, trace)

def Ry(rho, spin_system, angle, target, amplitudes, time, trace=None):
    return rotate(rho, spin_system, angle, PIBY2, target, amplitudes, time, trace)

def Rz(rho, spin_system, angle, target, amplitudes, time, trace=None):
    if angle == 0:
        return rho, time

    rho, time = Rx(rho, spin_system, -PIBY2, target, amplitudes, time, trace)
    rho, time = Ry(rho, spin_system, angle, target, amplitudes, time, trace)
    return Rx(rho, spin_system, PIBY2, target, amplitudes, time, trace)

def X(rho, spin_system, target, amplitudes, time, trace=None):
    return Rx(rho, spin_system, PI, target, amplitudes, time, trace)

def Y(rho, spin_system, target, amplitudes, time, trace=None):
    return Ry(rho, spin_system, PI, target, amplitudes, time, trace)

def Z(rho, spin_system, target, amplitudes, time, trace=None):
    return Rz(rho, spin_system, PI, target, amplitudes, time, trace)

def H(rho, spin_system, target, amplitudes, time, trace=None):
    rho, time = Rx(rho, spin_system, PI, target, amplitudes, time, trace)
    return Ry(rho, spin_system, -PIBY2, target, amplitudes, time, trace)

def S(rho, spin_system, target, amplitudes, time, trace=None):
    return Rz(rho, spin_system, PIBY2, target, amplitudes, time, trace)

def T(rho, spin_system, target, amplitudes, time, trace=None):
    return Rz(rho, spin_system, PIBY4, target, amplitudes, time, trace)

def coupling_evolution(rho, spin_system, duration, control, target, amplitudes, time, trace=None):
    n = spin_system.n
    groups = [1]*n

    group = 2
    for i in range(n):
        if i not in (control, target):
            groups[i] = group
            group += 1

    segments = 1 << (n-1).bit_length()
    dt = duration/segments

    signs = np.array([
        [(-1)**((g & k).bit_count()) for g in groups]
        for k in range(segments)
    ])

    current = np.ones(n, dtype=int)

    for k, row in enumerate([*signs, np.ones(n, dtype=int)]):
        for i in range(n):
            if current[i] != row[i]:
                rho, time = Rx(rho, spin_system, PI, i, amplitudes, time, trace)

        current = row.copy()

        if k < segments:
            rho = pulses.apply_delay(rho, spin_system, dt)
            if trace is not None:
                trace("delay", time, dt, rho)
            time += dt

    return rho, time

def CZ(rho, spin_system, control, target, amplitudes, time, trace=None):
    J = spin_system.get_coupling(control, target)

    if J == 0:
        raise ValueError("Control and target spins are not coupled")

    s = np.sign(J)
    duration = 1/(2*abs(J))

    rho, time = coupling_evolution(rho, spin_system, duration, control, target, amplitudes, time, trace)
    rho, time = Rz(rho, spin_system, -s*PIBY2, control, amplitudes, time, trace)
    rho, time = Rz(rho, spin_system, -s*PIBY2, target, amplitudes, time, trace)

    return rho, time


def CX(rho, spin_system, control, target, amplitudes, time, trace=None):
    rho, time = Ry(rho, spin_system, -PIBY2, target, amplitudes, time, trace)
    rho, time = CZ(rho, spin_system, control, target, amplitudes, time, trace)
    rho, time = Ry(rho, spin_system, PIBY2, target, amplitudes, time, trace)

    return rho, time