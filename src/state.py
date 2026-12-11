import numpy as np
from . import system
from . import hamiltonian
from . import gates
from . import operators
from scipy.linalg import expm

def pure_state(psi):
    # rho = |psi><psi|.
    return np.outer(psi, np.conj(psi))

def basis_state(n, index):
    # constructs a computational basis density matrix: rho = |k><k|.
    mat = np.zeros((2**n, 2**n))
    mat[index, index]=1
    return mat

def mixed_state(states, probabilities):
    # constructs a statistical ensemble: rho = Σ_i p_i |psi_i><psi_i|.
    return np.sum(np.asarray(probabilities)[:, None, None] * np.array([pure_state(i) for i in states]), axis=0)

def maximally_mixed(n):
    # maximally mixed state: rho = ID/d, where d = 2^n.
    d = 2**n
    return np.eye(d)/d

def thermal_state(spin_system):
    # gibbs equilibrium state: rho = exp(-beta*hbar*H_lab)/Z.
    # partition function: Z = Tr[exp(-beta*hbar*H_lab)].
    H =  hamiltonian.laboratory(spin_system)
    minE = np.linalg.eigvalsh(H).min()
    weights = expm(-system.HBAR * spin_system.beta * (H-minE*np.eye(spin_system.dim)))
    return weights / np.trace(weights)

def pseudopure_state(n, index, epsilon):
    # pseudo-pure state: rho = (1-epsilon)*ID/d + epsilon*|k><k|.
    return (1-epsilon) * maximally_mixed(n) + epsilon * basis_state(n, index)

def bloch_vector(rho, i):
    # reduced single-spin state: rho_i = Tr_(j != i)(rho).
    # bloch vector: r_i = (Tr(rho_i*X), Tr(rho_i*Y), Tr(rho_i*Z))
    rho_i = partial_trace(rho, [i])

    return np.array([
        [expectation(rho_i, operators.X)],
        [expectation(rho_i, operators.Y)],
        [expectation(rho_i, operators.Z)]
    ]).real

def prepare(rho, spin_system, bitstring="00"):
    # prepares an approximate two-qubit pseudo-pure state by temporal averaging.
    # cyclically permutes |01>, |10>, |11> while ideally preserving |00>.

    # Experiment 1: No operation
    rho1 = rho.copy()

    # Experiment 2: CX(0, 1) -> CX(1, 0)
    rho2 = gates.CX(rho.copy(), spin_system, 0, 1)
    rho2 = gates.CX(rho2, spin_system, 1, 0)

    # Experiment 3: CX(1, 0) -> CX(0, 1)
    rho3 = gates.CX(rho.copy(), spin_system, 1, 0)
    rho3 = gates.CX(rho3, spin_system, 0, 1)

    # Temporal averaging
    rho = (rho1 + rho2 + rho3)/3

    # cyclically permute and average the populations of |01>, |10>, and |11> while preserving |00> to approximate a pseudo-pure state from thermal equilibrium.


    for i, bit in enumerate(bitstring):
        if bit == "1":
            rho = gates.X(rho, spin_system, i)

    return rho

def expectation(rho, operator):
    # expectation value: <A> = Tr(rho*A) = Σ_ij rho_ij * A_ji.
    return np.sum(rho * operator.T)

def purity(rho):
    # purity: P = Tr(rho^2) = Σ_ij |rho_ij|^2 for Hermitian rho.
    # pure states have P = 1; maximally mixed states have P = 1/d.
    return np.sum(np.abs(rho)**2) # hermitian

def partial_trace(rho, keep):
    # reduced density matrix: rho_A = Tr_B(rho_AB).
    # traces out discarded spins to obtain the retained subsystem.
    n = rho.shape[0].bit_length() - 1
    keep = set(keep)
    discard = sorted(set(range(n)) - keep, reverse=True)
    rho = rho.reshape((2,) * (2*n))
    for i in discard:
        rho = np.trace(rho, axis1=i, axis2=i+n)
        n -= 1
    return rho.reshape(2**n, 2**n)

def validate_state(rho, tol=1e-10):
    shape = rho.shape
    if (shape[0]!=shape[1]):
        raise ValueError("Density Matrix must be Square")
    if not (shape[0] & (shape[0] - 1)) == 0:
        raise ValueError("Density Matrix size must be power of 2")
    if not np.all(np.isfinite(rho)):
        raise ValueError("Density Matrix entries must be finite")
    if not np.allclose(rho, rho.conj().T, atol=tol, rtol=0):
        raise ValueError("Density Matrix must be Hermitian")
    if not np.isclose(np.trace(rho), 1, atol=tol, rtol=0):
        raise ValueError("Density Matrix must have Trace of 1")
    if not np.all(np.linalg.eigvalsh(rho) >= -tol):
        raise ValueError("Density Matrix must be positive semidefinite")
    