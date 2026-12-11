import numpy as np
from . import pulses

PI = np.pi
PIBY2 = PI/2
PIBY4 = PIBY2/2

HARD_AMPLITUDE = 50000

def rotate(rho, spin_system, angle, phase, target=None):
    if angle == 0:
        return rho

    # apply to all
    if target is None:
        return pulses.rotation_pulse(rho, spin_system, angle, HARD_AMPLITUDE, phase)

    spectator = 1 - target
    duration = PI / abs(spin_system.offset(spectator) - spin_system.offset(target))

    correction = -spin_system.offset(target)*duration
    correction = (correction + PI) % (2*PI) - PI

    # Sequence:
    # R_phi(angle/2, all)
    # -> Delay(duration)
    # -> Rz(correction, all)
    # -> R_phi(angle/2, all)
    # -> Delay(duration)
    # -> Rz(correction, all)

    # Target rotations add; spectator rotations cancel
    # in the ideal limit.

    rho = rotate(rho, spin_system, angle/2, phase)
    rho = pulses.apply_delay(rho, spin_system, duration)
    rho = Rz(rho, spin_system, correction)

    rho = rotate(rho, spin_system, angle/2, phase)
    rho = pulses.apply_delay(rho, spin_system, duration)
    rho = Rz(rho, spin_system, correction)

    return rho

def Rx(rho, spin_system, angle, target=None):
    return rotate(rho, spin_system, angle, 0, target)

def Ry(rho, spin_system, angle, target=None):
    return rotate(rho, spin_system, angle, PIBY2, target)


def Rz(rho, spin_system, angle, target=None):
    if angle == 0:
        return rho

    # Rx(-pi/2, all) -> Ry(angle, target) -> Rx(pi/2, all)
    rho = Rx(rho, spin_system, -PIBY2)
    rho = Ry(rho, spin_system, angle, target)
    rho = Rx(rho, spin_system, PIBY2)

    return rho

def X(rho, spin_system, target):
    return Rx(rho, spin_system, PI, target)

def Y(rho, spin_system, target):
    return Ry(rho, spin_system, PI, target)

def Z(rho, spin_system, target):
    return Rz(rho, spin_system, PI, target)

def H(rho, spin_system, target):
    # Rx(pi) -> Ry(-pi/2)
    rho = Rx(rho, spin_system, PI, target)
    rho = Ry(rho, spin_system, -PIBY2, target)
    return rho

def S(rho, spin_system, target):
    #  Rz(pi/2)
    return Rz(rho, spin_system, PIBY2, target)

def T(rho, spin_system, target):
    # Rz(pi/4)
    return Rz(rho, spin_system, PIBY4, target)

def coupling_evolution(rho, spin_system, duration):
    # Delay(t/2) -> Rx(pi, all) -> Delay(t/2) -> Rx(-pi, all)
    rho = pulses.apply_delay(rho, spin_system, duration/2)
    rho = Rx(rho, spin_system, PI)
    rho = pulses.apply_delay(rho, spin_system, duration/2)
    rho = Rx(rho, spin_system, -PI)

    return rho


def CZ(rho, spin_system, control, target):
    # coupling_evolution(1/2|J|) -> Rz(-s*pi/2, all)

    J = spin_system.get_coupling(control, target)
    s = np.sign(J)
    duration = 1/(2*np.abs(J))

    rho = coupling_evolution(rho, spin_system, duration)
    rho = Rz(rho, spin_system, -s*PIBY2)

    return rho

def CX(rho, spin_system, control, target):
    # Ry(-pi/2, target) -> CZ(control, target) -> Ry(pi/2, target)
    rho = Ry(rho, spin_system, -PIBY2, target)
    rho = CZ(rho, spin_system, control, target)
    rho = Ry(rho, spin_system, PIBY2, target)

    return rho