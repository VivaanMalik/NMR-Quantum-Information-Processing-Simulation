import numpy as np
from . import system, hamiltonian, gates, operators, pulses, sequence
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

def transition_lines(spin_system):
    ss = spin_system
    lines = []
    for i in range(ss.n):
        mask = 1 << (ss.n-1-i)
        for a in range(ss.dim):
            if a & mask:
                continue
            b = a | mask
            offset = sum(
                ss.get_coupling(i, j) *
                (0.5 if not a & (1 << (ss.n-1-j)) else -0.5)
                for j in range(ss.n) if j != i
            )
            frequency = ss.resonance_frequency(i) + offset
            lines.append((a, b, i, offset, frequency))
    return lines

def pps_error(rho, index):
    d = rho.shape[0]
    n = d.bit_length()-1

    epsilon = polarization(rho, index)

    if epsilon <= 0:
        return np.inf

    identity = maximally_mixed(n)
    reference = pseudopure_state(n, index, epsilon)

    return (
        np.linalg.norm(rho-reference) /
        np.linalg.norm(reference-identity)
    )

def polarization(rho, index=0):
    # epsilon = (d*rho(0,0) -1)/(d-1    )
    d = rho.shape[0]
    return (d*rho[index, index].real-1)/(d-1)

def prepare(rhos, spin_system, positions, amplitudes, time, gradient_strength, gradient_duration, bitstring=None, tol=0.03, max_pulses=60, spatial_systems=None, history=None):
    ss = spin_system

    if spatial_systems is None:
        spatial_systems = [ss]*len(rhos)
    if len(spatial_systems) != len(rhos):
        raise ValueError("Spatial ensemble size mismatch")

    positions = np.asarray(positions)
    rhos = np.asarray(rhos)
    amplitudes = system.handle_scalar_parameter(amplitudes, ss.n)

    if bitstring is None:
        bitstring = "0"*ss.n
    if len(bitstring) != ss.n or set(bitstring)-{"0", "1"}:
        raise ValueError("Invalid target bitstring")

    target = int(bitstring, 2)
    # Preserve the initially most populated energy level
    anchor = int(np.argmax(np.diag(rhos.mean(axis=0)).real))
    lines = transition_lines(ss)
    edges = []

    # Determine individually addressable transitions
    for a, b, i, offset, f in lines:
        if anchor in (a, b):
            continue
        gap = min((abs(f-q[4]) / max(1, abs(ss.gamma[q[2]]/ss.gamma[i])) for q in lines if q[:3] != (a, b, i)), default=np.inf)
        if gap > 1e-6:
            amplitude = min(amplitudes[i], 0.05*gap)
            edges.append((a, b, i, offset, amplitude))

    # Check that all remaining energy levels can be connected
    if pps_error(rhos.mean(axis=0), anchor) > tol:
        seen = {next(a for a in range(ss.dim) if a != anchor)}
        while True:
            new = (seen | {b for a, b, *_ in edges if a in seen} | {a for a, b, *_ in edges if b in seen})
            if new == seen:
                break
            seen = new

        if len(seen) != ss.dim-1:
            raise ValueError(
                "Unresolved transitions: population equalization "
                "graph is disconnected"
            )

    # Equalize the remaining populations
    for k in range(max_pulses):
        rho = rhos.mean(axis=0)
        if pps_error(rho, anchor) <= tol:
            break

        populations = np.diag(rho).real
        a, b, i, offset, amplitude = max(edges, key=lambda e: abs(populations[e[0]]-populations[e[1]]))
        # Physical transition-selective 90-degree pulse
        rhos = pulses.apply_ensemble( rhos, spatial_systems, pulses.rotation_pulse, i, np.pi/2, amplitude, time, phase=0, carrier_offset=offset)

        duration = 1/(4*amplitude)
        sequence.record_operation(history, ss, spatial_systems, positions, "rf", time, duration, target=i, angle=np.pi/2, amplitude=amplitude, phase=0, carrier_offset=offset, source="prepare")
        time += duration
        sequence.record_state(history, "rf", time, rhos, source="prepare")

        # Physical gradient with varying gradient moment
        G = gradient_strength * (0.5 + 0.5*((k*np.sqrt(2)) % 1))
        rhos = np.array([
            pulses.gradient(r, local_ss, G, gradient_duration, z)
            for r, local_ss, z in zip(rhos, spatial_systems, positions)
        ])

        sequence.record_operation(history, ss, spatial_systems, positions, "gradient", time, gradient_duration, strength=G, source="prepare")
        time += gradient_duration
        sequence.record_state(history, "gradient", time, rhos, source="prepare")


    error = pps_error(rhos.mean(axis=0), anchor)
    if error > tol:
        raise RuntimeError(f"PPS not reached: relative error {error:.3%}")

    for i in range(ss.n):
        if (anchor ^ target) & (1 << (ss.n-1-i)):
            rhos, time = sequence.apply_gate_ensemble( gates.X, rhos, ss, spatial_systems, positions, (i,), amplitudes, time, history, source="prepare")

    # Verify the final prepared state
    error = pps_error(rhos.mean(axis=0), target)
    if error > tol:
        raise RuntimeError(f"Final PPS error: {error:.3%}")

    return rhos, time

def effective_state(rho, epsilon):
    if abs(epsilon) < 1e-15:
        raise ValueError("Reference polarization is zero")

    d = rho.shape[0]
    identity = np.eye(d) / d
    return identity + (rho - identity) / epsilon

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

def thermal_ensemble(spatial_systems):
    if not len(spatial_systems):
        raise ValueError("Empty spatial ensemble")

    d = spatial_systems[0].dim

    result = np.empty((len(spatial_systems), d, d), dtype=complex )

    for indices in pulses.spatial_groups(spatial_systems, rf=False):
        result[indices] = thermal_state(spatial_systems[indices[0]])

    return result