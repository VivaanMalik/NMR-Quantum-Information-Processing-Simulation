import numpy as np
from scipy.linalg import expm
from scipy.special import expit
from scipy.integrate import solve_ivp
from . import operators
from . import system

def propagator(H, t):
    return expm(-1j* H * t)

def apply_unitary(rho, U):
    return U @ rho @ U.conj().T

def relaxation_operators(spin_system:system.SpinSystem):
    n = spin_system.n
    R1 = spin_system.R1
    R2 = spin_system.R2
    w = np.array([spin_system.resonance_angular_frequency(i) for i in range(n)])
    beta = spin_system.beta

    population_0 = expit(-beta * system.HBAR * w)
    population_1 = 1 - population_0

    R_phi = R2 - R1/2

    L_plus_coeff = np.sqrt(R1*population_0)
    L_plus = [L_plus_coeff[i] * operators.embed(operators.Ip, i, n) for i in range(n)]

    L_minus_coeff = np.sqrt(R1*population_1)
    L_minus = [L_minus_coeff[i] * operators.embed(operators.Im, i, n) for i in range(n)]

    L_phi_coeff = np.sqrt(2*R_phi)
    L_phi = [L_phi_coeff[i] * operators.embed(operators.Iz, i, n) for i in range(n)]

    return L_plus + L_minus + L_phi

def lindblad_rhs(rho, H, collapse_ops):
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