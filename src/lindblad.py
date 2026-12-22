import warnings
import numpy as np

from scipy import sparse
from scipy.linalg import expm
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, expm_multiply

class LINDBLAD_SOLVER:
    AUTO = "auto"
    DENSE = "dense"
    BLOCK = "block"
    SPARSE = "sparse"
    MATRIX_FREE = "matrix_free"

LINDBLAD_SOLVERS = (LINDBLAD_SOLVER.AUTO, LINDBLAD_SOLVER.DENSE, LINDBLAD_SOLVER.BLOCK, LINDBLAD_SOLVER.SPARSE, LINDBLAD_SOLVER.MATRIX_FREE)

def is_diagonal(H):
    return np.count_nonzero(H) == np.count_nonzero(np.diag(H))

def select_solver(H, t, spin_system):
    solver = spin_system.lindblad_solver

    if solver not in LINDBLAD_SOLVERS:
        raise ValueError("Unknown Lindblad solver")
    if solver == LINDBLAD_SOLVER.BLOCK and not is_diagonal(H):
        raise ValueError("Block solver requires a diagonal Hamiltonian")
    if solver != LINDBLAD_SOLVER.AUTO:
        return solver

    d = spin_system.dim

    if d <= 8:
        return LINDBLAD_SOLVER.DENSE
    if is_diagonal(H) and d <= 128:
        return LINDBLAD_SOLVER.BLOCK

    radius = np.max(np.sum(np.abs(H), axis=1))
    stiff = 2 * radius * t > 200

    if stiff and d <= 32:
        return LINDBLAD_SOLVER.DENSE
    if stiff:
        warnings.warn("Large Lindblad phase span: exponential action may be slow", RuntimeWarning, stacklevel=2)

    return LINDBLAD_SOLVER.SPARSE if d <= 128 else LINDBLAD_SOLVER.MATRIX_FREE

def _terms(H, collapse):
    H = sparse.csr_matrix(H, dtype=complex)
    d = H.shape[0]
    terms = []
    source = np.zeros((d, d), dtype=complex)

    for C in collapse:
        C = sparse.csr_matrix(C, dtype=complex)
        C.eliminate_zeros()

        if C.nnz == 0:
            continue

        Cd = C.getH().tocsr()
        A = Cd @ C
        source += (C @ Cd - A).toarray()
        terms.append((C, Cd, A))

    return H, terms, source.ravel()/d

def _sparse_generator(H, terms, source):
    d = H.shape[0]
    I = sparse.eye(d, dtype=complex, format="csr")
    L = -1j * (sparse.kron(H, I, format="csr") - sparse.kron(I, H.T, format="csr"))

    for C, Cd, A in terms:
        L += (sparse.kron(C, C.conjugate(), format="csr") - 0.5 * sparse.kron(A, I, format="csr") - 0.5 * sparse.kron(I, A.T, format="csr"))

    augmented = sparse.bmat([[L, sparse.csr_matrix(source[:, None])], [None, sparse.csr_matrix((1, 1), dtype=complex)]], format="csr")
    augmented.eliminate_zeros()

    return augmented

def _csr_bytes(A):
    return A.data.nbytes + A.indices.nbytes + A.indptr.nbytes

def _step_from_action(d, action, nbytes, xp=np):
    reference = xp.eye(d)/d

    def step(rho):
        rho = xp.asarray(rho)
        shape = rho.shape

        if shape[-2:] != (d, d):
            raise ValueError("Wrong density matrix dimensions")

        r = rho.reshape(-1, d, d)

        trace = xp.trace(r, axis1=-2, axis2=-1)
        background = trace[:, None, None]*reference

        vectors = xp.concatenate([(r-background).reshape(-1, d*d), trace[:, None]], axis=1)

        result = action(vectors.T).T

        return (result[:, :-1].reshape(r.shape) + background).reshape(shape)

    step.cache_nbytes = nbytes + reference.nbytes

    return step

def prepare_sparse(H, t, collapse):
    H, terms, source = _terms(H, collapse)
    d = H.shape[0]

    L = _sparse_generator(H, terms, source) * t
    trace = L.diagonal().sum()

    def action(X):
        return expm_multiply(L, X, traceA=trace)

    return _step_from_action(d, action, _csr_bytes(L))

def prepare_block(H, t, collapse, xp=np):
    if not is_diagonal(H):
        raise ValueError("Block solver requires a diagonal Hamiltonian")

    H, terms, source = _terms(H, collapse)
    d = H.shape[0]

    L = _sparse_generator(H, terms, source)
    count, labels = connected_components(L.astype(bool), directed=False)
    order = np.argsort(labels, kind="stable")
    sizes = np.bincount(labels, minlength=count)

    groups = {}

    for idx in np.split(order, np.cumsum(sizes)[:-1]):
        groups.setdefault(len(idx), []).append(idx)

    blocks = []
    nbytes = 0

    for size, indices in groups.items():
        indices = np.stack(indices)
        P = np.stack([L[idx][:, idx].toarray() * t for idx in indices])

        # Remove and restore the common oscillation
        # of each block.
        center = (1j * np.trace(P, axis1=-2, axis2=-1).imag / size)
        diagonal = np.arange(size)
        P[:, diagonal, diagonal] -= center[:, None]
        P = expm(P) * np.exp(center)[:, None, None]

        blocks.append((xp.asarray(indices), xp.asarray(P)))
        nbytes += indices.nbytes + P.nbytes

    def action(X):
        out = xp.empty_like(X, dtype=complex)
        for indices, P in blocks:
            out[indices] = P @ X[indices]

        return out

    return _step_from_action(d, action, nbytes, xp)

def prepare_matrix_free(H, t, collapse):
    H, terms, source = _terms(H, collapse)

    d = H.shape[0]
    size = d*d + 1

    def left(A, x):
        b = len(x)
        return (A @ x.transpose(1, 0, 2).reshape(d, b*d)).reshape(d, b, d).transpose(1, 0, 2)

    def right(x, A):
        return left(A.T, x.swapaxes(-1, -2)).swapaxes(-1, -2)

    def apply(X, adjoint=False):
        X = np.asarray(X).reshape(size, -1)
        x = X[:-1].T.reshape(-1, d, d)
        sign = 1j if adjoint else -1j

        y = sign * (left(H, x) - right(x, H))

        for C, Cd, A in terms:
            a, b = (Cd, C) if adjoint else (C, Cd)
            y += (right(left(a, x), b) - 0.5 * (left(A, x) + right(x, A)))

        out = np.zeros(X.shape, dtype=complex)
        out[:-1] = y.reshape(-1, d*d).T

        if adjoint:
            out[-1] = source.conj() @ X[:-1]
        else:
            out[:-1] += source[:, None] * X[-1]

        return t*out

    L = LinearOperator((size, size),matvec=apply,matmat=apply,rmatvec=lambda X: apply(X, True),rmatmat=lambda X: apply(X, True),dtype=np.complex128)
    trace = t * sum(abs(C.diagonal().sum())**2 - d*A.diagonal().sum() for C, Cd, A in terms)

    def action(X):
        return expm_multiply(L, X, traceA=trace)

    nbytes = (_csr_bytes(H) + source.nbytes + sum(     _csr_bytes(A)     for term in terms     for A in term ))

    return _step_from_action(d, action, nbytes)