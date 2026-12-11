import numpy as np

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

def embed(operator, target, n):
    # ID^⊗target ⊗ A ⊗ ID^⊗(n-target-1).
    ops = [ID]*n
    ops[target]=operator
    return kron_all(ops)

def commutator(A, B):
    # [A, B]
    return A @ B - B @ A