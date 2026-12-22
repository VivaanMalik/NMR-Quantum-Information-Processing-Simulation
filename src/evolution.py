import numpy as np
from scipy.linalg import expm
from scipy.special import expit
from collections import OrderedDict
from threading import RLock
from . import operators, system, lindblad, backend

PROPAGATOR_CACHE_LIMIT = 64 * 1024**2
PROPAGATOR_CACHE_ENTRIES = 1024

_propagator_cache = OrderedDict()
_cache_lock = RLock()
_cache_bytes = 0

def propagator(H, t, xp=np):
    return backend.matrix_exponential(-1j*xp.asarray(H, dtype=complex)*t, xp)

def apply_unitary(rho, U):
    xp = backend.array_module(rho)
    U = backend.asarray(U, xp)
    return U @ rho @ U.conj().T

def relaxation_operators(spin_system:system.SpinSystem):
    # L+ = sqrt(R1*p0)*I+, L- = sqrt(R1*p1)*I-,
    # L_phi = sqrt(2*R_phi)*Iz, R_phi = R2 - R1/2.
    n = spin_system.n
    R1 = spin_system.R1
    R2 = spin_system.R2
    w = np.array([spin_system.resonance_angular_frequency(i) + spin_system.field_angular_offset(i) for i in range(spin_system.n)])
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

def _prepare_dense_lindblad(H, t, spin_system, xp=np):
    H = xp.asarray(H, dtype=complex)
    d = spin_system.dim

    I = xp.eye(d)
    L = -1j * (xp.kron(H, I) - xp.kron(I, H.T))
    source = xp.zeros((d, d), dtype=complex)

    for C in relaxation_operators(spin_system):
        C = xp.asarray(C, dtype=complex)
        A = C.conj().T @ C

        L += xp.kron(C, C.conj()) - 0.5*xp.kron(A, I) - 0.5*xp.kron(I, A.T)
        source += C @ C.conj().T - A

    reference = I/d

    L_aug = xp.zeros((d*d + 1, d*d + 1), dtype=complex)
    L_aug[:-1, :-1] = L
    L_aug[:-1, -1] = (source/d).ravel()

    P = backend.matrix_exponential(L_aug*t, xp)

    def step(rho):
        trace = xp.trace(rho, axis1=-2, axis2=-1)
        background = trace[..., None, None]*reference
        delta = rho - background

        vectors = xp.concatenate([delta.reshape(rho.shape[:-2] + (d*d,)), trace[..., None]], axis=-1)

        result = vectors @ P.T

        return result[..., :-1].reshape(rho.shape) + background

    step.cache_nbytes = P.nbytes + reference.nbytes

    return step

def prepare_lindblad(H, t, spin_system, solver=None):
    if not np.isfinite(t) or t < 0:
        raise ValueError("Evolution duration must be finite and nonnegative")

    if solver is None:
        solver = lindblad.select_solver(H, t, spin_system)

    xp = backend.solver_module(spin_system, solver)

    if solver == "dense":
        step = _prepare_dense_lindblad(H, t, spin_system, xp)
    elif solver == "block":
        step = lindblad.prepare_block(H, t, relaxation_operators(spin_system), xp)
    else:
        prepare = {"sparse": lindblad.prepare_sparse, "matrix_free": lindblad.prepare_matrix_free}[solver]
        step = prepare(H, t, relaxation_operators(spin_system))

    return backend.wrap_step(step, xp)

def evolve_relaxation(rho, H, t, spin_system):
    return prepare_lindblad(H, t, spin_system)(rho)

def prepare_exponential_relaxation(t, spin_system, xp=None):
    if not np.isfinite(t) or t < 0:
        raise ValueError("Evolution duration must be finite and nonnegative")
    
    xp = backend.module(spin_system.device) if xp is None else xp
    n = spin_system.n
    d = spin_system.dim

    w = np.array([
        spin_system.resonance_angular_frequency(i)
        + spin_system.field_angular_offset(i)
        for i in range(n)
    ])

    p0 = expit(-spin_system.beta * system.HBAR * w)
    e1 = np.exp(-spin_system.R1 * t)
    e2 = np.exp(-spin_system.R2 * t)

    def step(rho):
        batch_shape = rho.shape[:-2]
        b = len(batch_shape)
        rho = xp.asarray(rho, dtype=complex).reshape(batch_shape + (2,) * (2*n))

        for i in range(n):
            blocks = xp.moveaxis(rho, (b+i, b+n+i), (0, 1))
            out = blocks.copy()
            total = blocks[0, 0] + blocks[1, 1]

            out[0, 0] = e1[i]*blocks[0, 0] + (1-e1[i])*p0[i]*total
            out[1, 1] = e1[i]*blocks[1, 1] + (1-e1[i])*(1-p0[i])*total
            out[0, 1] *= e2[i]
            out[1, 0] *= e2[i]
            
            rho = xp.moveaxis(out, (0, 1), (b+i, b+n+i))
        return rho.reshape(batch_shape + (d, d))
    
    return backend.wrap_step(step, xp)

def exponential_relaxation(rho, t, spin_system):
    return prepare_exponential_relaxation(t, spin_system)(rho)

def _build_evolution(H, t, spin_system, solver=None):
    mode = spin_system.evolution_mode

    if not np.isfinite(t) or t < 0:
        raise ValueError("Evolution duration must be finite and nonnegative")

    if mode not in ("unitary", "exponential", "lindblad"):
        raise ValueError("Unknown evolution mode")

    if t == 0:
        return lambda rho: rho

    xp = backend.module(spin_system.device)

    if mode == "unitary":
        U = propagator(H, t, xp)
        Udag = U.conj().T
        return backend.wrap_step(lambda rho: U @ rho @ Udag, xp)

    if mode == "lindblad":
        return prepare_lindblad(H, t, spin_system, solver)

    steps = max(1, int(np.ceil(t/spin_system.split_step)))
    dt = t/steps

    U = propagator(H, dt/2, xp)
    Udag = U.conj().T
    relax = prepare_exponential_relaxation(dt, spin_system, xp).native

    def step(rho):
        for _ in range(steps):
            rho = U @ rho @ Udag
            rho = relax(rho)
            rho = U @ rho @ Udag

        return rho

    return backend.wrap_step(step, xp)

def clear_propagator_cache():
    global _cache_bytes

    with _cache_lock:
        _propagator_cache.clear()
        _cache_bytes = 0

def _relaxation_key(ss):
    w = tuple(ss.resonance_angular_frequency(i) + ss.field_angular_offset(i) for i in range(ss.n))
    return (tuple(ss.R1), tuple(ss.R2), ss.beta, w)

def prepare_evolution(H, t, spin_system):
    global _cache_bytes

    ss = spin_system
    mode = ss.evolution_mode

    if not np.isfinite(t) or t <= 0 or mode not in ("lindblad", "unitary", "exponential"):
        return _build_evolution(H, t, ss)

    H = np.ascontiguousarray(H)
    d = ss.dim
    itemsize = max(16, H.dtype.itemsize)

    solver = (lindblad.select_solver(H, t, ss) if mode == "lindblad" else None)
    params = (() if mode == "unitary" else _relaxation_key(ss))
    split = (ss.split_step if mode == "exponential" else None)
    key = (backend.cache_key(ss.device), mode, solver, t, split, H.shape, H.dtype.str, H.tobytes(), params)

    with _cache_lock:
        if key in _propagator_cache:
            _propagator_cache.move_to_end(key)
            return _propagator_cache[key][0]

    step = _build_evolution(H, t, ss, solver)
    size = H.nbytes + 1024 + getattr(step, "cache_nbytes", itemsize*2*d*d + 24*ss.n)

    if size > PROPAGATOR_CACHE_LIMIT:
        return step

    with _cache_lock:
        if key in _propagator_cache:
            _propagator_cache.move_to_end(key)
            return _propagator_cache[key][0]

        while _propagator_cache and (_cache_bytes + size > PROPAGATOR_CACHE_LIMIT or len(_propagator_cache) >= PROPAGATOR_CACHE_ENTRIES):
            _, (_, removed_size) = (_propagator_cache.popitem(last=False))
            _cache_bytes -= removed_size

        _propagator_cache[key] = (step, size)
        _cache_bytes += size

    return step

def evolve(rho, H, t, spin_system):
    return prepare_evolution(H, t, spin_system)(rho)