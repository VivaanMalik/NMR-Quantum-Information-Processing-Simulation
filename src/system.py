import numpy as np
from scipy import constants
from . import backend

HBAR = constants.hbar
KB = constants.Boltzmann

def handle_scalar_parameter(x, n):
    # helper func to broadcast a scalar parameter across n spins
    if np.isscalar(x):
        return np.full(n, x)

    arr = np.asarray(x)
    if arr.shape != (n,):
        raise ValueError(f"Expected length {n}, but got shape {arr.shape}")
    return arr

# gyromagnetic ratio for spin 1/2 nuclei
class NUCLEI_SPECIES:
    H1    = "H1"
    C13   = "C13"
    N15   = "N15"
    F19   = "F19"
    P31   = "P31"
    Cd113 = "Cd113"

class EVOLUTION_MODE:
    UNITARY = "unitary"
    EXPONENTIAL = "exponential"
    LINDBLAD = "lindblad"

GYROMAGNETIC_RATIOS = {
    "H1":    2.67522e8,
    "C13":   6.72828e7,
    "N15":  -2.71262e7,
    "F19":   2.51662e8,
    "P31":   1.08291e8,
    "Cd113":-5.9609e7
}

class SpinSystem:
    def __init__(self, species, B0, chemical_shifts, T1, T2, temperature=300, evolution_mode="lindblad", split_step=1e-3, lindblad_solver="auto", device="cpu"):
        """
        __init__
            nucleus	            Common nuclear species	                    String      (str)
            B0	                Static magnetic field	                    T           (float)
            chemical_shifts	    Array of chemical shifts for each spin	    ppm         (float)
            T1	                Scalar or array of relaxation times	        s           (float)
            T2	                Scalar or array of relaxation times	        s           (float)
            temperature	        System temperature	                        K           (float)
            evolution_mode      unitary/exponential/lindblad                String      (str)
        """
        backend.module(device)
        self.device = device

        self.chemical_shifts = np.atleast_1d(np.asarray(chemical_shifts, dtype=float))
        self.nucleus_species = handle_scalar_parameter(species, self.n)

        # checks [AI] -------
        for ns in self.nucleus_species:
            if ns not in GYROMAGNETIC_RATIOS:
                raise ValueError(f"Unsupported nucleus: {species}")
        if not np.isfinite(B0) or B0 <= 0:
            raise ValueError("B0 must be finite and positive")
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("Temperature must be finite and positive")

        if self.chemical_shifts.ndim != 1 or self.chemical_shifts.size == 0:
            raise ValueError("Chemical shifts must be a non-empty 1D array")
        if not np.all(np.isfinite(self.chemical_shifts)):
            raise ValueError("Chemical shifts must be finite")

        T1 = handle_scalar_parameter(T1, self.n).astype(float)
        T2 = handle_scalar_parameter(T2, self.n).astype(float)

        if not np.all(T1 > 0):
            raise ValueError("T1 must be positive")
        if not np.all(T2 > 0):
            raise ValueError("T2 must be positive")
        if np.any(T2 > 2 * T1):
            raise ValueError("T2 cannot exceed 2*T1")

        if not np.isfinite(split_step) or split_step <= 0:
            raise ValueError("Invalid splitting timestep")

        # checks [AI] -------
        self.gamma = np.array([GYROMAGNETIC_RATIOS[s] for s in self.nucleus_species])
        self.B0 = B0
        self.temperature = temperature
        self.I = 0.5 # nuclear spin quantum no.
        self.T1 = T1
        self.T2 = T2
        self.field_offset = 0.0  # Local deviation from B0, in tesla
        self.rf_scale = 1.0
        self.couplings = {}
        if evolution_mode not in ("unitary", "exponential", "lindblad"):
            raise ValueError("Unknown evolution mode")
        self.evolution_mode = evolution_mode
        self.split_step = split_step

        if lindblad_solver not in ("auto", "dense", "block", "sparse", "matrix_free"):
            raise ValueError("Unknown Lindblad solver")

        self.lindblad_solver = lindblad_solver
        self.rf_amplitude_error = {ch: 0.0 for ch in self.channels}
        self.rf_phase_error = {ch: 0.0 for ch in self.channels}
    
    #props
    @property
    def n(self):
        # no. of spins in system
        return len(self.chemical_shifts)

    @property
    def dim(self):
        # hilbert space dimension
        return 2**self.n

    @property
    def beta(self):
        # inverse thermal energy: beta = 1/(k_B * T).
        return 1 / (KB * self.temperature)

    @property
    def R1(self):
        # longitudinal relaxation rate: R1 = 1/T1.
        return 1/self.T1

    @property
    def R2(self):
        # transverse relaxation rate: R2 = 1/T2.
        return 1/self.T2

    @property
    def channels(self):
        return list(dict.fromkeys(self.nucleus_species))

    def channel_spins(self, species):
        return np.flatnonzero(self.nucleus_species == species)

    @property
    def larmor_angular_frequency(self):
        # larmor angular frequency: omega_0 = -gamma * B0.
        return -self.gamma * self.B0

    @property
    def larmor_frequency(self):
        # angular frequency to signed frequency: f0 = omega_0/(2*pi).
        return self.larmor_angular_frequency/(2*np.pi)

    def resonance_angular_frequency(self, i):
        # omega_i = omega_0 * (1 + delta_i * 10^-6).
        # laboratory-frame resonance frequency including chemical shift.
        self._validate_index(i)
        return self.larmor_angular_frequency[i] * (1 + self.chemical_shifts[i] * 1e-6)

    def resonance_frequency(self, i): # fi
        return self.resonance_angular_frequency(i)/(2*np.pi)

    def field_angular_offset(self, i):
        return (-self.gamma[i] * self.field_offset * (1 + self.chemical_shifts[i]*1e-6))

    @property
    def reference_chemical_shift(self):
        out = np.zeros(self.n)

        for species in self.channels:
            indices = self.channel_spins(species)
            shifts = self.chemical_shifts[indices]

            out[indices] = (shifts.min() + shifts.max())/2

        return out

    @property
    def reference_angular_frequency(self):
        return self.larmor_angular_frequency * (1 + self.reference_chemical_shift*1e-6)

    @property
    def reference_frequency(self):
        return self.reference_angular_frequency/(2*np.pi)

    def offset(self, i):
        return self.larmor_angular_frequency[i] * (self.chemical_shifts[i] - self.reference_chemical_shift[i])*1e-6

    # val
    def _validate_index(self, i):
        # ensures valid spin: 0<=i<n
        if not isinstance(i, (int, np.integer)) or not 0 <= i < self.n:
            raise IndexError(f"Invalid spin index: {i}")

    # coupling management
    def add_coupling(self, i, j, J):
        # registers scalar coupling J_ij in Hz between two distinct spins
        self._validate_index(i) 
        self._validate_index(j)
        if i == j:
            raise ValueError("Self-coupling is not allowed")
        if not np.isfinite(J):
            raise ValueError("J-coupling must be finite")

        self.couplings[tuple(sorted((i, j)))] = J

    def get_coupling(self, i, j):
        # returns the scalar coupling J_ij, or zero if no coupling is defined.
        self._validate_index(i)
        self._validate_index(j)

        return self.couplings.get(tuple(sorted((i, j))), 0.0)