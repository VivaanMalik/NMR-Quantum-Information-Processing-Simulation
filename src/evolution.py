import numpy as np
from scipy.linalg import expm
from scipy.special import expit
from scipy.integrate import solve_ivp
from . import operators
from . import system

def propagator(H, t):
    # U(t) = exp(-iHt).
    return expm(-1j* H * t)

def apply_unitary(rho, U):
    # rho' = U rho U†.
    return U @ rho @ U.conj().T

def relaxation_operators(spin_system:system.SpinSystem):
    # L+ = sqrt(R1*p0)*I+, L- = sqrt(R1*p1)*I-,
    # L_phi = sqrt(2*R_phi)*Iz, R_phi = R2 - R1/2.
    n = spin_system.n
    R1 = spin_system.R1
    R2 = spin_system.R2
    w = np.array([spin_system.resonance_angular_frequency(i) for i in range(n)])
    beta = spin_system.beta

    # boltzmann stats
    population_0 = expit(-beta * system.HBAR * w)
    population_1 = 1 - population_0

    R_phi = R2 - R1/2

    # |1> -> |0>
    L_plus_coeff = np.sqrt(R1*population_0)
    L_plus = [L_plus_coeff[i] * operators.embed(operators.Ip, i, n) for i in range(n)]

    # |0> -> |1>
    L_minus_coeff = np.sqrt(R1*population_1)
    L_minus = [L_minus_coeff[i] * operators.embed(operators.Im, i, n) for i in range(n)]

    # dephasing
    L_phi_coeff = np.sqrt(2*R_phi)
    L_phi = [L_phi_coeff[i] * operators.embed(operators.Iz, i, n) for i in range(n)]

    return L_plus + L_minus + L_phi

def lindblad_rhs(rho, H, collapse_ops):
    # lindblad master equation
    # d(rho)/dt = -i[H,rho] + Σ_k (L_k rho L_k† - 1/2{L_k†L_k,rho}).
    drho = -1j * (H @ rho - rho @ H)

    for L in collapse_ops:
        Ldag = L.conj().T
        A = Ldag @ L

        drho += L @ rho @ Ldag - 0.5 * (A @ rho + rho @ A)

    return drho

def evolve_relaxation(rho, H, t, spin_system):
    if t == 0:
        return rho

    collapse_ops = relaxation_operators(spin_system)
    d = spin_system.dim

    def rhs(time, y):
        return lindblad_rhs(y.reshape(d, d), H, collapse_ops).ravel()

    sol = solve_ivp(
        rhs,
        (0, t),
        rho.astype(complex).ravel(),
        method="DOP853",
        t_eval=[t],
        rtol=1e-9,
        atol=1e-12
    )

    if not sol.success:
        raise RuntimeError(sol.message)

    return sol.y[:, -1].reshape(d, d)

def exponential_relaxation(rho, t, spin_system):
    n = spin_system.n
    w = np.array([spin_system.resonance_angular_frequency(i) for i in range(n)])
    p0 = expit(-spin_system.beta * system.HBAR * w)
    e1 = np.exp(-spin_system.R1 * t)
    e2 = np.exp(-spin_system.R2 * t)

    rho = np.asarray(rho, dtype=complex).reshape((2,) * (2*n))
    for i in range(n):
        blocks = np.moveaxis(rho, (i, n+i), (0, 1))
        out = blocks.copy()
        total = blocks[0, 0] + blocks[1, 1]
        out[0, 0] = e1[i]*blocks[0, 0] + (1-e1[i])*p0[i]*total
        out[1, 1] = e1[i]*blocks[1, 1] + (1-e1[i])*(1-p0[i])*total
        out[0, 1] *= e2[i]
        out[1, 0] *= e2[i]
        rho = np.moveaxis(out, (0, 1), (i, n+i))

    return rho.reshape(spin_system.dim, spin_system.dim)

def evolve(rho, H, t, spin_system):
    # all modes have same H
    mode = spin_system.evolution_mode
    if t < 0:
        raise ValueError("Negative evolution duration")
    if mode not in ("unitary", "exponential", "lindblad"):
        raise ValueError("Unknown evolution mode")
    if t == 0:
        return rho

    if mode == "unitary":
        return apply_unitary(rho, propagator(H, t))

    if mode == "lindblad":
        return evolve_relaxation(rho, H, t, spin_system)

    # Strang splitting: coherent half-step, exact local relaxation, coherent half-step. 1ms for step
    steps = max(1, int(np.ceil(t / 1e-3)))
    dt = t / steps
    U = propagator(H, dt/2)

    for _ in range(steps):
        rho = apply_unitary(rho, U)
        rho = exponential_relaxation(rho, dt, spin_system)
        rho = apply_unitary(rho, U)

    return rho