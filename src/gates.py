import numpy as np
from . import pulses

PI = np.pi
PIBY2 = PI/2
PIBY4 = PIBY2/2

HARD_AMPLITUDE = 50000

def rotate(rho, spin_system, angle, phase, target=None, history=None):
    if angle == 0:
        return rho
    if target is None:
        for channel in spin_system.channels:
            rho = pulses.rotation_pulse(rho, spin_system, angle, HARD_AMPLITUDE, phase, channel=channel, history=history)
        return rho

    channel = spin_system.nucleus_species[target]
    indices = spin_system.channel_spins(channel)

    def hard(rho, angle, phase, species=channel):
        return pulses.rotation_pulse(rho, spin_system, angle, HARD_AMPLITUDE, phase, channel=species, history=history)

    if len(indices) == 1:
        return hard(rho, angle, phase)
    if len(indices) != 2:
        raise NotImplementedError("Composite selectivity requires two spins per channel")
    spectator = next(i for i in indices if i != target)
    separation = abs(spin_system.offset(spectator) - spin_system.offset(target))
    if separation == 0:
        raise ValueError("Spins are not frequency distinguishable")
    duration = PI / separation
    correction = -spin_system.offset(target)*duration
    other_channels = [s for s in spin_system.channels if s != channel]
    for _ in range(2):
        rho = hard(rho, angle/2, phase)
        rho = pulses.apply_delay(rho, spin_system, duration/2, history=history)
        for s in other_channels:
            rho = hard(rho, PI, 0, s)
        rho = pulses.apply_delay(rho, spin_system, duration/2, history=history)
        for s in other_channels:
            rho = hard(rho, -PI, 0, s)
        rho = hard(rho, -PIBY2, 0)
        rho = hard(rho, correction, PIBY2)
        rho = hard(rho, PIBY2, 0)
    return rho

def Rx(rho, spin_system, angle, target=None, history=None):
    return rotate(rho, spin_system, angle, 0, target, history)

def Ry(rho, spin_system, angle, target=None, history=None):
    return rotate(rho, spin_system, angle, PIBY2, target, history)

def Rz(rho, spin_system, angle, target=None, history=None):
    if angle == 0:
        return rho
    if target is None:
        rho = Rx(rho, spin_system, -PIBY2, history=history)
        rho = Ry(rho, spin_system, angle, history=history)
        return Rx(rho, spin_system, PIBY2, history=history)
    channel = spin_system.nucleus_species[target]
    rho = pulses.rotation_pulse(rho, spin_system, -PIBY2, HARD_AMPLITUDE, 0, channel=channel, history=history)
    rho = Ry(rho, spin_system, angle, target, history)
    return pulses.rotation_pulse(rho, spin_system, PIBY2, HARD_AMPLITUDE, 0, channel=channel, history=history)

def X(rho, spin_system, target, history=None):
    return Rx(rho, spin_system, PI, target, history)

def Y(rho, spin_system, target, history=None):
    return Ry(rho, spin_system, PI, target, history)

def Z(rho, spin_system, target, history=None):
    return Rz(rho, spin_system, PI, target, history)

def H(rho, spin_system, target, history=None):
    # Rx(pi) -> Ry(-pi/2)
    rho = Rx(rho, spin_system, PI, target, history)
    rho = Ry(rho, spin_system, -PIBY2, target, history)
    return rho

def S(rho, spin_system, target, history=None):
    #  Rz(pi/2)
    return Rz(rho, spin_system, PIBY2, target, history)

def T(rho, spin_system, target, history=None):
    # Rz(pi/4)
    return Rz(rho, spin_system, PIBY4, target, history)

def coupling_evolution(rho, spin_system, duration, control, target, history=None):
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
        for channel in spin_system.channels:
            indices = spin_system.channel_spins(channel)
            flips = [i for i in indices if current[i] != row[i]]
            if len(flips) == len(indices):
                rho = pulses.rotation_pulse(rho, spin_system, PI, HARD_AMPLITUDE, 0, channel=channel, history=history)
            else:
                for i in flips:
                    rho = Rx(rho, spin_system, PI, target=i, history=history)
        current = row.copy()
        if k < segments:
            rho = pulses.apply_delay(rho, spin_system, dt, history=history)

    return rho

def CZ(rho, spin_system, control, target, history=None):

    J = spin_system.get_coupling(control, target)

    if J == 0:
        raise ValueError("Control and target spins are not coupled")

    s = np.sign(J)
    duration = 1/(2*abs(J))

    rho = coupling_evolution(rho, spin_system, duration, control, target, history)
    rho = Rz(rho, spin_system, -s*PIBY2, control, history)
    rho = Rz(rho, spin_system, -s*PIBY2, target, history)

    return rho

def CX(rho, spin_system, control, target, history=None):
    # Ry(-pi/2, target) -> CZ(control, target) -> Ry(pi/2, target)
    rho = Ry(rho, spin_system, -PIBY2, target, history=history)
    rho = CZ(rho, spin_system, control, target, history=history)
    rho = Ry(rho, spin_system, PIBY2, target, history=history)

    return rho