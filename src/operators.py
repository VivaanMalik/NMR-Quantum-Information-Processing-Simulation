import numpy as np
from functools import lru_cache

# pauli matrices
X = np.array([[0, 1],
              [1, 0]], dtype=complex)
PauliX = X

Y = np.array([[0, -1j],
              [1j, 0]], dtype=complex)
PauliY = Y

Z = np.array([[1, 0],
              [0, -1]], dtype=complex)
PauliZ = Z

# Identity
ID = np.eye(2, dtype=complex)
Identity = ID

# dimensionless spin operators
Ix = X/2
Iy = Y/2
Iz = Z/2

# raising and lowering operators: I± = Ix ± iIy.
# used in relaxation modelling and signal detection.
Ip = Ix + 1j * Iy
Im = Ix - 1j * Iy

# helper funcs
def kron_all(operators):
    # A0 ⊗ A1 ⊗ ... ⊗ An.
    out = operators[0]
    for i in operators[1:]:
        out = np.kron(out, i)
    return out

@lru_cache(maxsize=128)
def _embed_cached(data, dtype, target, n):
    op = np.frombuffer(data, dtype=np.dtype(dtype)).reshape(2, 2)

    ops = [ID] * n
    ops[target] = op

    result = kron_all(ops)
    result.setflags(write=False)

    return result


def embed(operator, target, n):
    op = np.asarray(operator)

    output_bytes = ((2**n)**2 * np.result_type(op.dtype, ID.dtype).itemsize)
    if (op.shape == (2, 2) and op.dtype.kind in "biufc" and output_bytes <= 256 * 1024):
        return _embed_cached(op.tobytes(), op.dtype.str, target, n).copy()

    ops = [ID] * n
    ops[target] = operator

    return kron_all(ops)

def commutator(A, B):
    # [A, B]
    return A @ B - B @ A