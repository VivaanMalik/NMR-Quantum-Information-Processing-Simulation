import warnings
import numpy as np
from functools import lru_cache
from scipy.linalg import expm

class DEVICE:
    CPU = "cpu"
    CUDA = "cuda"

@lru_cache(maxsize=1)
def cuda():
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("No CUDA devices")
    except Exception as exc:
        raise RuntimeError("CUDA requires CuPy and a working NVIDIA CUDA driver") from exc

    return cp

def module(device):
    if device == "cpu":
        return np
    if device == "cuda":
        return cuda()
    raise ValueError("Unknown computation device")

def array_module(x):
    return cuda() if hasattr(type(x), "__cuda_array_interface__") else np

def asarray(x, xp):
    if xp is np and array_module(x) is not np:
        return cuda().asnumpy(x)
    return xp.asarray(x)

def to_numpy(x):
    return asarray(x, np)

def cache_key(device):
    xp = module(device)
    return ("cpu",) if xp is np else ("cuda", int(xp.cuda.runtime.getDevice()))

def solver_module(spin_system, solver=None):
    xp = module(spin_system.device)

    if xp is not np and solver in ("sparse", "matrix_free"):
        warnings.warn("Sparse and matrix-free Lindblad evolution currently run on CPU", RuntimeWarning, stacklevel=2)
        return np

    return xp

def execution_module(spin_system):
    if spin_system.evolution_mode == "lindblad" and spin_system.lindblad_solver in ("sparse", "matrix_free"):
        return np

    return module(spin_system.device)

def matrix_exponential(A, xp):
    if xp is np:
        return expm(A)

    from cupyx.scipy.linalg import expm as cuda_expm
    return cuda_expm(A)

def wrap_step(step, xp):
    def wrapped(rho):
        original = array_module(rho)
        return asarray(step(asarray(rho, xp)), original)

    wrapped.xp = xp
    wrapped.native = step

    if hasattr(step, "cache_nbytes"):
        wrapped.cache_nbytes = step.cache_nbytes

    return wrapped