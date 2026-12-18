# NMR QIP Simulator — Documentation

[README](README.md) · [Tutorial](TUTORIAL.md)

This reference describes the current code-driven interface in `src/`,
including automatic all-channel acquisition and independent excitation
readouts. Spin indices are zero-based. Spin 0 is the leftmost (most significant)
bit in a computational-basis label, so X on spin 0 maps `|00>` to `|10>`.

## 1. Spin system

```python
import src as nmr

ss = nmr.SpinSystem(
    species=["H1", "C13"], B0=9.4,
    chemical_shifts=[8.02, 79.19],
    T1=[9.9, 18.5], T2=[3.3, 0.3],
    temperature=300, evolution_mode="exponential",
)
ss.add_coupling(0, 1, 215)
```

| Parameter | Units / meaning |
| --- | --- |
| `species` | One nuclide string (broadcast to every spin), or one string per spin: H1, C13, N15, F19, P31, Cd113 |
| `B0` | Static field, T |
| `chemical_shifts` | One value per spin, ppm; defines the spin count |
| `T1`, `T2` | Positive scalar or per-spin array, s; T2 ≤ 2T1 |
| `temperature` | K; default 300 |
| `evolution_mode` | `"unitary"`, `"exponential"`, or `"lindblad"` (default) |
| `add_coupling(i, j, J)` | Register or replace pairwise scalar coupling in Hz |
| `get_coupling(i, j)` | Return J in Hz (0 if undefined) |

Useful properties: `n`, `dim` (= 2ⁿ), `gamma` (rad s⁻¹ T⁻¹), `R1`,
`R2` (s⁻¹), `channels` (unique species), `reference_frequency` (array in Hz)
and `reference_chemical_shift` (array in ppm). Methods
`channel_spins(species)`, `resonance_frequency(i)` (Hz) and `offset(i)`
(rad/s) select or characterize spins.

Each species has a common rotating-frame reference, centered between its
minimum and maximum chemical shifts. A species containing only one spin is
automatically on resonance with its own reference transmitter, even if its
absolute chemical shift is not zero.

## 2. Hamiltonians and conventions

Dimensionless spin operators are used: $\hat I_\alpha=\sigma_\alpha/2$;
$\mathbb{1}$ denotes identity, not the spin quantum number $I=1/2$.
The simulator's Hamiltonians are physical energy divided by $\hbar$, in rad/s.

$$
\omega_{0i}=-\gamma_i B_0,\qquad
\omega_i=\omega_{0i}(1+\delta_i10^{-6})
$$

$$
\Delta\omega_i=\omega_{0i}(\delta_i-\delta_{\mathrm{ref},i})10^{-6}
$$

$$
H_Z=\sum_i\omega_i\hat I_{zi},\qquad
H_J=2\pi\sum_{i<j}J_{ij}\hat I_{zi}\hat I_{zj}
$$

$$
H_{\mathrm{lab}}=H_Z+H_J,\qquad
H_{\mathrm{int}}=\sum_i\Delta\omega_i\hat I_{zi}+H_J
$$

For a channel of driven spins $C$ with numerical RF amplitude $A$ (Hz),
RF phase $\phi$ and carrier offset $f_c$ (Hz),

$$
H_{\mathrm{RF}}=-2\pi A\sum_{i\in C}\mathrm{sgn}(\gamma_i)
(\cos\phi\,\hat I_{xi}+\sin\phi\,\hat I_{yi})
$$

$$
H_{\mathrm{total}}=H_{\mathrm{int}}-2\pi f_c\sum_{i\in C}\hat I_{zi}
+H_{\mathrm{RF}}.
$$

A pulse evolves the state under this Hamiltonian and transforms it back to
the common reference frame afterward. During an ordinary delay, only the
internal Hamiltonian and the selected relaxation model act.

Inspect static terms with `sim.H_lab`, `sim.H_zeeman`, `sim.H_cs`,
`sim.H_J`, `sim.H_internal`. Inspect the RF, offset and total terms of an
executed pulse using the corresponding `sim.history` entry. Hamiltonian
modules also expose `laboratory(ss)`, `internal(ss, carrier_offset=0, channel=None)`,
`rf(ss, amplitude, phase, channel=None)` and
`total(ss, amplitude, phase, carrier_offset=0, channel=None)`.

## 3. Initialization and state

```python
sim = nmr.Simulator(ss, initialization="pps", bitstring="00")
```

| Initialization | Result |
| --- | --- |
| `"thermal"` (default) | Normalized Gibbs state of the laboratory Hamiltonian |
| `"pure"` | Exact computational-basis projector, useful as a theoretical diagnostic |
| `"pps"` | Direct, idealized pseudo-pure state for the specified basis bitstring |
| `"custom"` | Valid user-supplied physical density matrix via `rho=matrix`; optional `epsilon` |

For `"pure"` and `"pps"`, omitted `bitstring` means all zeros.
Direct PPS accepts optional `epsilon`; otherwise the thermal reference is
used. Pure initialization sets it to 1. Custom initialization defaults to 1.

Alternatively, `sim.prepare("00")` resets to thermal equilibrium and runs
temporal averaging via physical gate sequences. It is approximate and needs
appropriate couplings and selectivity. `sim.reset(...)` clears histories and
uses the same initialization arguments as the constructor.

For $d=2^n$:

$$
\rho_{\mathrm{thermal}}=\frac{e^{-\beta\hbar H_{\mathrm{lab}}}}
{\operatorname{Tr}(e^{-\beta\hbar H_{\mathrm{lab}}})},\quad
\beta=(k_BT)^{-1}
$$

$$
\rho_{\mathrm{PPS}}=(1-\epsilon)\frac{\mathbb{1}}{d}
+\epsilon|b\rangle\langle b|,
\qquad
\rho_{\mathrm{eff}}=\frac{\mathbb{1}}{d}
+\frac{\rho-\mathbb{1}/d}{\epsilon}.
$$

The default thermal reference is
$\epsilon=(d\rho_{0,0}-1)/(d-1)$, where the matrix entry denotes the
all-zero basis state for any spin count. The physical matrix `sim.rho`
is normalized to trace one. `sim.rho_eff` is computed on access and only
represents a valid logical density matrix when its eigenvalues, trace and
Hermiticity satisfy the density-matrix constraints. It is undefined at
zero reference polarization. The traceless deviation matrix is
$\rho-\mathbb{1}/d$.

## 4. Pulses, gates and delays

All angles and phases are in radians. Times are in seconds; amplitude and
carrier offset are in Hz.

| Simulator method | Action |
| --- | --- |
| `apply_pulse(amplitude, duration, phase=0, carrier_offset=0, channel=None)` | Apply a raw rectangular RF pulse |
| `rotation_pulse(angle, amplitude, phase=0, carrier_offset=0, channel=None)` | Calibrated nominal rotation, adjusting phase for the sign of gamma and angle |
| `delay(duration)` | Free evolution under internal Hamiltonian |
| `RX(angle, target=None)`, `RY(...)`, `RZ(...)` | Physical rotations; omitted target applies the rotation across all spins |
| `X(target)`, `Y(target)`, `Z(target)` | Pauli rotations |
| `H(target)`, `S(target)`, `T(target)` | Hadamard and phase gates |
| `CX(control, target)`, `CZ(control, target)` | Controlled logic through scalar-coupling evolution and RF sequences |

For nominal angle $\theta$, $t_p=|\theta|/(2\pi A)$. The actual rotation
can differ because internal interactions and relaxation continue during
finite-duration pulses. Raw `apply_pulse` uses the RF-phase/sign convention
of the Hamiltonian above; `rotation_pulse` compensates for gyromagnetic
sign. Use an explicit species for raw pulses in a heteronuclear experiment.

Selective rotations on a channel with two spins use finite pulses and
chemical-shift evolution. They require distinct resonance offsets.
Individual targeted composite rotations with more than two spins on the
same species are not implemented. Controlled gates need nonzero direct J;
the idealized coupling-evolution duration is $1/(2|J|)$ for CZ, with extra
pulses and refocusing in the actual sequence.

## 5. Evolution models

| Mode | Model |
| --- | --- |
| `unitary` | $U=e^{-iHt}$, $\rho'=U\rho U^\dagger$; no relaxation |
| `exponential` | Exact independent-spin dissipative channels combined with coherent half-steps by Strang splitting (≤1 ms steps) |
| `lindblad` | Adaptive numerical integration of the Lindblad master equation |

$$
\frac{d\rho}{dt}=-i[H,\rho]+\sum_k
\left(L_k\rho L_k^\dagger-\tfrac12\{L_k^\dagger L_k,\rho\}\right)
$$

Independent-spin longitudinal and transverse rates are $R_1=1/T_1$,
$R_2=1/T_2$, and pure dephasing $R_\phi=R_2-R_1/2$. Relaxation applies during
pulses, delays and acquisitions. In the simple undriven isolated-spin case,
longitudinal deviations from equilibrium decay as $e^{-t/T_1}$ and
transverse magnetization as $e^{-t/T_2}$. The unitary mode suppresses both,
but still includes all configured coherent interactions.

## 6. State analysis

| Method / property | Return |
| --- | --- |
| `sim.rho`, `sim.rho_eff` | Physical and polarization-rescaled density matrices |
| `sim.epsilon` | Reference polarization |
| `sim.probabilities(effective=True)` | Real diagonal of the chosen matrix (validate before interpreting as probabilities) |
| `sim.expectation(operator, effective=True)` | Trace of the chosen matrix times the operator |
| `sim.partial_trace(keep, effective=True)` | Reduced density matrix of retained spins in original spin order |
| `sim.bloch_vector(target, effective=True)` | Single-spin X, Y, Z expectation values, shape (3, 1) |
| `sim.purity(effective=False)` | Trace of squared chosen density matrix |

```python
import numpy as np

Z0 = nmr.operators.embed(nmr.operators.Z, 0, ss.n)
print(sim.expectation(Z0))
print(sim.partial_trace([0]))
print(sim.bloch_vector(0).ravel())
nmr.state.validate_state(sim.rho_eff, tol=1e-8)
```

The validation call raises an exception for a nonphysical effective matrix.
For thermal or distorted PPS states, inspect the physical matrix instead;
do not clip negative entries to manufacture a probability distribution.

## 7. Spectroscopic acquisition

```python
readout = sim.readout(
    spectral_width=500, time_domain_points=1024, zero_fill=2,
    phase=0, carrier_offset=0, ppm=False, channel=None, excite=True,
)
```

| Parameter | Meaning |
| --- | --- |
| `spectral_width` | Spectral **half-width**, Hz (sample rate = 2 SW) |
| `time_domain_points` | Number of complex FID samples |
| `zero_fill` | FFT length multiplier, normally an integer ≥ 1 |
| `phase` | Receiver zero-order phase correction, radians |
| `carrier_offset` | Receiver offset from that channel's reference, Hz |
| `ppm` | Return referenced chemical shifts rather than receiver-relative Hz offsets |
| `channel` | Species string; omitted acquires every species |
| `excite` | Default False: acquire existing transverse coherence. True: independently apply a nominal 90° Y readout pulse to a copy of the current state for each selected species |

For one selected channel, return value is
`(times, fid_signal, frequencies, spectrum)`. Omitting the channel in a
multi-species system returns a dictionary with a tuple for each species.
Omitting the channel in a single-species system still returns a tuple.

```python
all_readouts = sim.readout(500, 1024, 2, excite=True)
times, fid, freqs, spectrum = all_readouts["H1"]  # mixed-species example
# Independent settings, if necessary:
carbon = sim.readout(300, 2048, 4, channel="C13", excite=True)
```

Both acquisition and optional excitation preserve `sim.rho`. The branch
pulse history and the acquisition state are recorded separately. Acquisition
is independent per species: it is not a sequence of destructive measurements
on one sample. Supplying different receiver settings does not alter the
readout pulse's reference carrier.

The sampling interval is $\Delta t=1/(2\mathrm{SW})$, acquisition duration
is approximately $N\Delta t$, true frequency resolution is approximately
$1/(N\Delta t)$, and FFT bin spacing is $1/(N\,\mathrm{zero\_fill}\,\Delta t)$.
Zero-filling interpolates the spectrum; it does not improve true resolving
power. Choose a bandwidth that contains all relevant transition offsets.

### Spectroscopic interpretation

The receiver for species $C$ detects

$$
F_+^{(C)}=\sum_{i\in C}(\hat I_{xi}+i\hat I_{yi}),\qquad
s_C(t)=\operatorname{Tr}[\rho(t)F_+^{(C)}].
$$

The real and imaginary components are the simulated transverse X and Y
expectation values. FFT transforms the complex FID:

$$
S(f_k)=\Delta t\,e^{-i\phi_{\mathrm{rec}}}
\sum_{m=0}^{N-1}s(m\Delta t)e^{-i2\pi f_k m\Delta t}.
$$

For the secular diagonal internal Hamiltonian, a single-spin flip connecting
basis states $a$ (spin bit 0) and $b$ (spin bit 1) produces a nominal line at
$f_{ab}=(E_a-E_b)/(2\pi)$, where $E_a,E_b$ are angular-frequency eigenvalues.
Its initial complex coefficient is $\rho_{ba}$ in the acquisition state.
A single resolved coupled pair gives two nominal lines per spin separated
by $|J|$. Phase, overlap, sampling and relaxation affect observed maxima.

With an ideal positive 90° Y rotation on the detected spin, a diagonal
population difference contributes to a line amplitude:

$$
\operatorname{Re} A_{ab}\approx
\frac{\epsilon}{2}(p_a-p_b),
\qquad p_a=\langle a|\rho_{\mathrm{eff}}|a\rangle.
$$

The dashboard fits the actual simulated complex FIDs to line shapes
$e^{(i2\pi f_{ab}-R_2)t}$ (no decay for unitary evolution). It uses fitted
signed real coefficients, calibrated reference polarization and the
normalization $\sum_a p_a=1$ to estimate the populations. It does not simply
read the final state's diagonal to produce the NMR population estimate.

For H1–C13 with spin 0 = H1, the differences are:

| H1 | C13 |
| --- | --- |
| $p_{00}-p_{10}$ | $p_{00}-p_{01}$ |
| $p_{01}-p_{11}$ | $p_{10}-p_{11}$ |

Together with normalization these constrain the four basis populations.
Peak height or magnitude alone is not a probability; the fit uses complex
FID coefficients. The displayed line candidates and initial nominal
transition amplitudes are model-derived, and should not be confused with
fitted experimental peak areas.

The estimator requires one spin per species, acquisitions from the same
displayed final state with `excite=True`, nonzero reference polarization
and distinct, in-band, sufficiently resolved transitions. It rejects
ill-conditioned fits or large residuals and inconsistent equations.
Spectator T1 exchange is not included in the damped-line fit; residual
coherences, relaxation and finite-duration excitation can bias the estimate
even if fit checks pass. It reports signed estimates instead of treating
out-of-range populations as probabilities. Full quantum state tomography
is not implemented. A Bell-state population distribution alone cannot
distinguish the coherent Bell state from a corresponding incoherent mixture.

## 8. Dashboard and history

```python
nmr.visualization.dashboard(
    sim, filename="results/experiment.html",
    shots=1024, seed=42, open_browser=False,
)
```

The dashboard loads the latest stored readout for each species. Pass a
specific tuple or channel-keyed dictionary as the second argument to display
particular acquisitions. The same simulator may have readouts from earlier
states; the population estimator checks that they belong to the displayed
output. External arrays may be plotted but do not carry state metadata.
The optional `rho` argument overrides the displayed final snapshot; it
does not change the simulation. `shots` controls synthetic projective
samples, not the number of physical acquisitions.

| Tab | What to inspect |
| --- | --- |
| Overview | Logical output, computed vs NMR-estimated populations, compact peak information |
| Quantum circuit | Recorded gate sequence and state-specific comparisons to ideal gates |
| Pulse sequence | Physical pulses/delays, their parameters and separate preparation/readout branches |
| Spectroscopy | Full FID and spectrum for each acquired channel; phase, units, zoom, pan, download |
| Quantum state | Effective or physical matrix, basis diagonal, Bloch vectors and synthetic shots |
| Hamiltonians | Static terms and evolution levels; per-pulse matrices are recorded in history |

The ideal comparisons are reference calculations, not how the physical gates
are applied. Fidelity is state-specific, not a full process/tomography metric;
invalid effective states are not assigned physical fidelity.

| Attribute | Contents |
| --- | --- |
| `sim.history` | Executed RF pulses and delays, including Hamiltonians |
| `sim.operation_history`, `sim.gate_history` | Operations, arguments and state snapshots; gate-only subset |
| `sim.preparation_history` | Temporal-averaging experiments |
| `sim.readout_history` | Per-channel acquisition arrays, parameters, excitation pulse branch and original/acquisition matrices |
| `sim.duration`, `sim.pulse_count`, `sim.delay_count` | Main physical circuit sequence metrics (separate readout/preparation branches excluded) |

Save or replay the main physical sequence:

```python
nmr.sequence.save(sim.history, "pulse_sequence.json")
replayed = nmr.Simulator(ss, initialization="pps", bitstring="00")
replayed.replay(nmr.sequence.load("pulse_sequence.json"))
```

Use compatible spin-system parameters and the same initial state for a
meaningful replay. The JSON stores physical pulse and delay parameters, not
complete matrices, readout results, or the original logical circuit object.

## 9. Troubleshooting

| Symptom | Check |
| --- | --- |
| Missing SciPy | Run `python -m pip install -r requirements.txt` with the interpreter used to execute the script |
| Flat FID from a computational-basis state | Use `excite=True`; longitudinal populations are not directly detected |
| Unexpected additional logical gate | Do not manually call RY for population readout if preserving the circuit; use independent excitation |
| No NMR population estimate | Check the estimator conditions above; the spectra and internal state remain available |
| Peaks near bandwidth boundaries | Increase spectral half-width to avoid aliasing; increase points for acquisition resolution |
| Negative effective eigenvalues | The PPS rescaling is nonphysical for this state; inspect the physical matrix |
| Large memory/runtime | Reduce spin count, acquisition sizes or unnecessary recorded operations |
