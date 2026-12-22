# NMR QIP simulator — physics and API reference

[README](README.md) · [Tutorial](TUTORIAL.md)

This document targets the pulse-based implementation with the four optional
histories and the offline workbench. It does not describe the earlier BASIC
simulator. Spin indices are zero-based, with spin 0 the most significant
computational-basis bit. All times are in seconds unless explicitly stated.

## 1. Spin system

### Constructor

```python
import src as nmr
ss = nmr.SpinSystem(
    species=["H1", "C13"], B0=9.4, chemical_shifts=[8.02, 79.19],
    T1=[9.9, 18.5], T2=[3.3, 0.3], temperature=300,
    evolution_mode="lindblad", split_step=1e-3, lindblad_solver="auto", device="cpu"
)
ss.add_coupling(0, 1, 215)
```

| Argument | Meaning |
|---|---|
| `species` | Species string or one string per spin; H1, C13, N15, F19, P31, Cd113 |
| `B0` | Positive static magnetic field in T |
| `chemical_shifts` | Nonempty vector of shifts in ppm; determines n |
| `T1, T2` | Scalar or length-n arrays in s; positive, T2 ≤ 2T1 |
| `temperature` | Positive temperature in K, default 300 |
| `evolution_mode` | `"lindblad"` (default), `"exponential"`, `"unitary"` |
| `split_step` | Maximum approximate Strang-splitting step in s; default 1 ms; unused in exact mode |
| `lindblad_solver` | `"auto"` (default), `"dense"`, `"block"`, `"sparse"`, `"matrix_free"` |
| `device` | `"cpu"` (default) or `"cuda"`; CUDA requires optional CuPy and a working NVIDIA driver |

`add_coupling(i,j,J)` sets symmetric scalar coupling in Hz; it accepts signed J,
rejects self-coupling and replaces an existing value. `get_coupling(i,j)`
returns zero for an undefined pair. Couplings are weak secular IzIz terms.
The model does not automatically verify the weak-coupling approximation.

Properties: `n`, `dim=2**n`, `beta`, `gamma` (signed rad s⁻¹ T⁻¹), `I=0.5`,
`T1`, `T2`, `R1=1/T1`, `R2=1/T2`, `channels` (first-occurrence order),
`larmor_angular_frequency`, `larmor_frequency`, `reference_chemical_shift`,
`reference_angular_frequency`, `reference_frequency`. The frequency properties
without “angular” are signed Hz. `channel_spins(species)` returns an array of
spin indices. `resonance_angular_frequency(i)`, `resonance_frequency(i)`,
`offset(i)` and `field_angular_offset(i)` characterize a spin.

| Configured nucleus | γ (rad s⁻¹ T⁻¹) |
|---|---:|
| H1 | +2.67522 × 10⁸ |
| C13 | +6.72828 × 10⁷ |
| N15 | −2.71262 × 10⁷ |
| F19 | +2.51662 × 10⁸ |
| P31 | +1.08291 × 10⁸ |
| Cd113 | −5.9609 × 10⁷ |

Transmitter calibration dictionaries `ss.rf_amplitude_error[channel]` (fractional)
and `ss.rf_phase_error[channel]` (rad) are initially zero. Set them before
constructing a simulator. `field_offset` (T) and `rf_scale` (dimensionless)
are nominal local multipliers/offsets, initially 0 and 1; the simulator
forms shallow copies for each spatial point. Do not rely on mutating the
original system after initialization to resynchronize all region parameters.

## 2. Operators, Hamiltonians and frames

The nuclear spin quantum number is $`I=1/2`$. The spin operators
$`\hat{I}_x=X/2,\hat{I}_y=Y/2,\hat{I}_z=Z/2`$ are dimensionless; the physical
angular momentum is ℏ times the spin operator. $`\mathbb{1}`$ denotes
the identity matrix. $`\hat{I}_\pm=\hat{I}_x\pm i\hat{I}_y`$.

The simulator stores $`H=H_{\mathrm{physical}}/\hbar`$, in rad/s.
For each spin:

$`\displaystyle \omega_{0i}=-\gamma_i B_0`$

$`\displaystyle \omega_i=\omega_{0i}(1+\delta_i10^{-6})`$

$`\displaystyle \Delta\omega_i=\omega_{0i}(\delta_i-\delta_{\mathrm{ref,i}})10^{-6}.`$

The channel reference shift is the midpoint of the minimum and maximum
shifts of that species. A single member has zero reference-frame offset.

$`\displaystyle H_Z=\sum_i\omega_{0i}\hat{I}_{zi},\qquad H_{CS}=\sum_i\omega_{0i}\delta_i10^{-6}\hat{I}_{zi}`$

$`\displaystyle H_J=2\pi\sum_{i<j}J_{ij}\hat{I}_{zi}\hat{I}_{zj},\qquad H_{\mathrm{inh}}=\sum_i[-\gamma_i\Delta B_0(1+\delta_i10^{-6})]\hat{I}_{zi}.`$

$`\displaystyle H_{\mathrm{lab}}=H_Z+H_{CS}+H_J+H_{\mathrm{inh}},\quad H_{\mathrm{int}}=\sum_i\Delta\omega_i\hat{I}_{zi}+H_J+H_{\mathrm{inh}}.`$

For an RF pulse nominally targeted at spin k, amplitude A in Hz, RF scale
$`s`$, fractional channel amplitude error $`e_A`$, and phase error $`e_\phi`$,

$`\displaystyle H_{RF}=2\pi A s(1+e_A)\sum_i\frac{\gamma_i}{\gamma_k} (\hat{I}_{xi}\cos(\phi+e_\phi)+\hat{I}_{yi}\sin(\phi+e_\phi)).`$

The transmitter angular frequency is
$`\omega_c=\omega_k+2\pi f_{\mathrm{offset}}`$.
During the rectangular RF pulse,

$`\displaystyle H_{\mathrm{tot}}=\sum_i(\omega_i-\omega_c)\hat{I}_{zi} +H_J+H_{RF}+H_{\mathrm{inh}}.`$

RF irradiation acts on **all spins**; off-resonance terms and signed γ
ratios account for cross-channel and same-channel effects. A target index
chooses a carrier and amplitude normalization, not a one-spin projector.
A channel may contain any number of spins, but individual addressability
depends on frequency separation, J splitting and pulse bandwidth. The
finite pulse is evolved in one transmitter frame; basis rotations transform
from and back to the per-species reference frames. For reference angular
frequencies $`r_i`$ and start time $`t_0`$, the entry rotation uses angles
$`(r_i-r_k)t_0`$ and the exit uses
$`-(r_i-r_k)t_0+(\omega_c-r_i)\tau`$, with
$`V=\exp[-i\sum_i\theta_i\hat{I}_{zi}]`$. These equations match the implemented
phase convention; do not substitute a different receiver or rotating-frame
convention in a reference comparison.

A longitudinal gradient G (T/m) at position z (m) adds
$`H_G=-Gz\sum_i\gamma_i\hat{I}_{zi}`$ to the internal Hamiltonian.

**Module APIs**

- `operators.X/Y/Z/ID/Ix/Iy/Iz/Ip/Im`, `embed(A,i,n)`,
  `kron_all(operators)`, `commutator(A,B)`.
- `hamiltonian.zeeman(ss)`, `chemical_shift(ss)`, `coupling(ss)`,
  `laboratory(ss)`, `field_inhomogeneity(ss)`, `internal(ss)`,
  `rf(ss, amplitude, phase, target)`,
  `total(ss, amplitude, phase, target, carrier_omega)`,
  `gradient(ss,strength,position)`.
- The simulator exposes nominal matrices via `H_lab`, `H_zeeman`, `H_cs`,
  `H_J`, `H_internal`. These are not spatial averages of propagators.

## 3. Time evolution and relaxation

For time-independent H the unitary evolution is

$`\displaystyle U(\tau)=e^{-iH\tau},\qquad \rho'=U\rho U^\dagger.`$

The default Lindblad mode solves the piecewise-constant master equation
with an augmented matrix exponential or exponential action, depending on the selected solver.

$`\displaystyle \dot\rho=-i[H,\rho]+\sum_l\left(L_l\rho L_l^\dagger-\tfrac{1}{2} \{L_l^\dagger L_l,\rho\}\right).`$

Let $`R_1=1/T_1`$, $`R_2=1/T_2`$,
$`R_\phi=R_2-R_1/2`$. For each spin use its signed local resonance
$`w_i=\omega_i+\omega_{\mathrm{inh,i}}`$ and
$`p_{0i}=[1+e^{\beta\hbar w_i}]^{-1},p_{1i}=1-p_{0i}`$:

$`\displaystyle L_+=\sqrt{R_1p_0}\hat{I}_+,\quad L_-=\sqrt{R_1p_1}\hat{I}_-,\quad L_\phi=\sqrt{2R_\phi}\hat{I}_z.`$

The implementation propagates the deviation
$`D=\rho-\mathrm{Tr}(\rho)\mathbb{1}/d`$ and an appended trace
coordinate to retain numerical accuracy for the tiny thermal deviation.
The augmented superoperator has dimension $`d^2+1=4^n+1`$.
Relaxation is local and independent, not a general Redfield cross-relaxation
or diffusion model. Its target populations are single-spin Boltzmann
populations; an interacting Gibbs density matrix need not be an exact
stationary state of these local dissipators.

The optional `"exponential"` evolution uses coherent half steps around an
exact local relaxation update, with at most `split_step` seconds per step:
$`\mathcal{U}(\Delta t/2)\mathcal{R}(\Delta t)\mathcal{U}(\Delta t/2)`$.
It is an approximation when H and relaxation do not commute; convergence
must be checked for long/driven pulses. `"unitary"` omits relaxation
deliberately. Both are optional analysis modes, not defaults.

### Exact Lindblad solvers and caching

The solver choices retain the same constant-H master equation, subject to
floating-point and exponential-action tolerances. The augmented operator
preserves the trace coordinate and avoids subtractive loss of the small
thermal deviation.

| Solver | Method | Scope |
|---|---|---|
| `DENSE` | Form and exponentiate the full augmented generator | Small systems or selected stiff cases |
| `BLOCK` | Identify connected generator components and exponentiate independent blocks, factoring common oscillation | Diagonal H only; no transverse RF |
| `SPARSE` | CSR augmented generator and SciPy exponential action | No full dense exponential |
| `MATRIX_FREE` | Apply the generator and its adjoint through spin-space matrix products using a LinearOperator | Avoids storing the Liouville generator |
| `AUTO` | d ≤ 8 dense; diagonal d ≤ 128 block; phase-span criterion > 200 and d ≤ 32 dense; otherwise d ≤ 128 sparse and larger matrix-free | Heuristic, not a universal fastest-solver guarantee |

The phase-span criterion uses `2*t*max(sum(abs(H), axis=1))`. Large phase
spans may make action methods slow. Explicit solver selection overrides the
heuristic. Forcing block mode for non-diagonal H raises ValueError.

`prepare_evolution(H,t,ss)` builds a callable, reused for identical
Hamiltonian bytes, duration, evolution mode, solver, device and relevant
relaxation/splitting parameters. The bounded process-wide LRU retains
at most 1,024 entries within an estimated 64 MiB map-storage budget.
These bounds are not peak RAM or VRAM guarantees. Use
`clear_propagator_cache()` before cold timing or to discard retained maps.
Batched inputs have shape (...,d,d).

CPU uses NumPy/SciPy. Optional CUDA uses CuPy and cupyx for dense
exponentiation and array operations; block exponentials are constructed on
CPU and applied on the selected array backend. Sparse and matrix-free
methods use SciPy and fall back to CPU with a warning when CUDA was requested.
Public simulator state, histories, tomography and readouts are NumPy arrays.
No real-GPU performance guarantee follows from CPU validation; run the
optional GPU example locally.

Module APIs: `evolution.propagator(H,t)`, `apply_unitary(rho,U)`,
`relaxation_operators(ss)`, `evolve_relaxation(rho,H,t,ss)`,
`exponential_relaxation(rho,t,ss)`, `evolve(rho,H,t,ss)`,
`prepare_evolution(H,t,ss)`, `prepare_lindblad(H,t,ss,solver=None)`,
`clear_propagator_cache()`.

## 4. Simulator and spatial ensemble

```python
sim = nmr.Simulator(
    ss, initialization="thermal", bitstring=None,
    gate_amplitude=[50000, 45000],
    sample_length=0.01, spatial_points=None,
    gradient_strength=0.3, gradient_duration=0.002,
    field_inhomogeneity=0.0, rf_inhomogeneity=0.0,
    receiver_noise=0.0, seed=None, history=None
)
```

Parameters after `bitstring` are keyword-only. `gate_amplitude` is required,
in Hz (positive scalar or length-n vector); no implicit choice of gate power.
Amplitudes must be finite and positive; durations finite and nonnegative.
Use valid spin indices and physically meaningful RF/gradient settings.

| Spatial/noise parameter | Meaning |
|---|---|
| `sample_length` | Sample extent L in m; default 0.01 |
| `spatial_points` | Number of equally weighted midpoint regions M; automatic if None |
| `gradient_strength`, `gradient_duration` | Default observation/preparation gradient G (T/m), duration (s) |
| `field_inhomogeneity` | Peak-to-peak linear B0 span in T across the nominal sample |
| `rf_inhomogeneity` | Peak-to-peak fractional linear RF scale span; 0 ≤ value < 2 |
| `receiver_noise` | Complex Gaussian noise RMS in native signal units; default zero |
| `seed` | NumPy random seed for readout/tomography receiver noise |
| `history` | Optional mapping of recognized history keys to Boolean flags |

Spatial midpoint $`z_m=[(m+1/2)/M-1/2]L`$.
Each region has separate density matrix and local field
$`B_0+\Delta B_{\mathrm{nominal}}+b z_m/L`$, and RF scale
$`s_{\mathrm{nominal}}(1+a z_m/L)`$, with b/a the field/RF spans respectively.
The simulator state is the arithmetic ensemble mean, not an average H.

`sim.rhos` shape (M,d,d); `sim.rho` shape (d,d); `sim.positions` shape (M,).
`sim.spatial_systems` contains region-specific system copies. Auto spatial
sampling uses max(101, ceil(|G| τ L Σ|γ_i|/(π/2))) based on the
configured gradient. Stronger manual or repeated gradients may need more
points; convergence of ensemble averaging must still be tested.

`sim.time` / `sim.duration` is elapsed physical sequence time. All spatial
regions experience the same scheduled primitive durations. This is not
wall-clock computation time. Readout and tomography do not advance it.

### Initialization, state analysis and PPS

`sim.reset(initialization="thermal", bitstring=None)` resets time and history
and returns to equilibrium, or calls physical prepare when `"pps"`.
Only `"thermal"` and `"pps"` are supported. Legacy `rho` and
`epsilon` arguments to reset are rejected when non-None; custom-state injection is not supported.
There is no `"pure"` or `"custom"` simulator mode.

$`\displaystyle \rho_{\mathrm{th}}=\frac{e^{-\beta\hbar H_{\mathrm{lab}}}} {\mathrm{Tr}(e^{-\beta\hbar H_{\mathrm{lab}}})}`$

$`\displaystyle \rho_{\mathrm{PPS}}=(1-\epsilon)\mathbb{1}/d+\epsilon|k\rangle\langle k|.`$

`sim.prepare(bitstring=None,tol=0.03,max_pulses=60)` restarts at thermal,
preserves the largest thermal population as an anchor, builds a graph of
non-anchor single-quantum transitions, selects an unresolved-free edge with
the largest population difference, applies a narrowband π/2 rectangular RF
pulse then a gradient, and repeats. The frequency of a transition is the
spin resonance plus $`\sum_{j\ne i}J_{ij}m_j`$, where $`m_j=\pm1/2`$ in
the other spins' computational configuration. The pulse amplitude is limited
to 5% of an estimated nearest effective gap, and to the supplied gate
amplitude. A disconnected graph raises ValueError; failure to reach tolerance
within the pulse budget raises RuntimeError. The final anchor-to-target X
pulses are also physical and can fail their own verification. Any basis target
is accepted syntactically, not guaranteed attainable.

The polarization and relative PPS error are defined by

$`\displaystyle \epsilon=\frac{d\rho_{kk}-1}{d-1},\qquad e_{\mathrm{PPS}}=\frac{\|\rho-\rho_{\mathrm{PPS}}\|_F} {\|\rho_{\mathrm{PPS}}-\mathbb{1}/d\|_F}.`$

Nonpositive polarization gives infinite PPS error. After a successful prepare,
`sim.epsilon` stores the initial reference polarization; `sim.rho_eff` uses

$`\displaystyle \rho_{\mathrm{eff}}=\mathbb{1}/d+(\rho-\mathbb{1}/d)/\epsilon.`$

When preparation has not established ε, effective analysis raises ValueError.
The effective state need not remain positive or be a physical density matrix
under relaxation/nonunital dynamics. Do not clip negative effective entries
or interpret them as literal probabilities. Use `sim.rho` for physical state.

| Public method | Return |
|---|---|
| `expectation(operator,effective=True)` | Tr(ρ A) |
| `purity(effective=False)` | Tr(ρ²) for Hermitian ρ |
| `partial_trace(keep,effective=True)` | Reduced state; kept spins appear in original order |
| `bloch_vector(target,effective=True)` | 3×1 array of X,Y,Z expectations |
| `probabilities(effective=True)` | Real diagonal, un-clipped |

`state` also exports mathematical matrix helpers: `pure_state(psi)`,
`basis_state(n,index)`, `mixed_state(states,probabilities)`,
`maximally_mixed(n)`, `thermal_state(ss)`,
`pseudopure_state(n,index,epsilon)`, `expectation`, `purity`,
`partial_trace`, `bloch_vector`, `transition_lines(ss)`,
`pps_error(rho,index)`, `polarization(rho,index=0)`,
`effective_state(rho,epsilon)`, `validate_state(rho,tol=1e-10)`.
These helpers do not create experimental states unless the actual
preparation sequence is performed.

## 5. Pulse control and logical gates

| Simulator method | Operation |
|---|---|
| `apply_pulse(target,amplitude,duration,phase=0,carrier_offset=0)` | Rectangular finite RF |
| `rotation_pulse(target,angle,amplitude,phase=0,carrier_offset=0)` | RF duration abs(angle)/(2πA); negative angle adds π to RF phase |
| `delay(duration)` | Free internal evolution |
| `gradient(strength,duration)` | Spatially dependent gradient plus internal evolution |
| `RX(angle,target)`, `RY(angle,target)`, `RZ(angle,target)` | Physical rotation sequences, angles in radians |
| `X(target)`, `Y(target)`, `Z(target)`, `H(target)`, `S(target)`, `T(target)` | Fixed-angle decompositions |
| `CX(control,target)`, `CZ(control,target)` | J-coupling sequences; coupling must be nonzero |

RF phase and rotation angles are radians; amplitudes and carrier offsets Hz.
Manual pulse amplitude is normalized on its target; the gate functions use
the supplied per-spin gate amplitude. Finite pulses include J coupling, offset,
inhomogeneity and selected relaxation mode. The target parameter cannot force
physical selectivity when other resonances overlap.

Low-level functions in `pulses.py` take a density matrix and SpinSystem:
`apply_pulse(rho,ss,target,amplitude,duration,start_time,phase=0,carrier_offset=0)`,
`rotation_pulse(rho,ss,target,angle,amplitude,start_time,phase=0,carrier_offset=0)`,
`apply_delay(rho,ss,duration)`, `gradient(rho,ss,strength,duration,position)`.
They return a density matrix, not a time. In contrast, `gates.py` functions
return `(rho,time)` and take `amplitudes,time,trace=None` after gate arguments.
Users should ordinarily call the public Simulator methods.

Chronological pulse order, left to right:

| Gate | Pulse sequence |
|---|---|
| RX(θ) | A rectangular rotation, RF phase 0 |
| RY(θ) | A rectangular rotation, RF phase π/2 |
| RZ(θ) | RX(−π/2), RY(θ), RX(+π/2) |
| X, Y, Z | RX(π), RY(π), RZ(π) |
| H | RX(π), RY(−π/2) |
| S, T | RZ(π/2), RZ(π/4) |
| CZ(c,t) | Refocused coupling for 1/(2 abs(J)), then RZ(−sgn(J)π/2) on c and t |
| CX(c,t) | RY(−π/2) on t, CZ(c,t), RY(+π/2) on t |

The coupling sequence assigns control/target the same nonzero Walsh sign
group and distinct nonzero groups to spectators; there are
$`2^{\lceil\log_2 n\rceil}`$ delay segments. Changes of sign are implemented
with physical X π pulses. In the ideal instantaneous-selective limit it
refocuses single-spin offsets and unwanted pair couplings while retaining
the chosen coupling. Finite duration and crosstalk change the result;
the simulator does not synthesize shaped/optimal-control selective gates.
No hard cap of two spins of the same species is imposed here.

## 6. Observation and spectroscopy

`sim.observation_block(channel=None,amplitude=50000)` **mutates** the
ensemble and advances time. It applies the configured gradient, then one
nominal π/2 Y pulse per requested species, carrier centered at its channel
reference. This is broadband channel excitation only if pulse bandwidth
covers the channel; off-resonance effects are still simulated. It does not
perform readout. If a reference circuit state is needed, copy it before the block.
For population readout of a two-spin Bell state, excite one channel in each
independent experiment: a gradient suppresses transverse coherence, then an
individual Y90 maps ZZ correlations to detectable XZ or ZX terms. Exciting
both channels can instead produce XX multiple-quantum terms. Preserve the
original spatial ensemble with `deepcopy(sim)` to run separate observation
experiments without repeating preparation. The correlation spectrum alone
does not verify the Bell coherence; use tomography before observation.

```python
rho_ref = sim.rho.copy()
t_ref = sim.time
sim.observation_block()
rho_acq = sim.rho.copy()
result = sim.readout(
    spectral_width=1500, time_domain_points=128, zero_fill=4,
    phase=0, carrier_offset=0, ppm=False, channel=None,
    line_broadening=0.0
)
```

`readout()` does **not** excite the sample, alter density matrices, advance the
sequence clock, or create histories. It does advance its receiver-noise RNG
when noise is enabled. With one channel it returns a `ReadoutResult` containing `times`, `raw_fid`,
`processed_fid`, `frequencies`, `spectrum` and `line_broadening`. With several
and channel=None it returns a dictionary mapping species to these objects;
a named channel returns a single object. Four-item unpacking/indexing is
backward compatible: `(times, raw_fid, frequencies, spectrum)`.

The convention in the current implementation is
$`\Delta t=1/(2\,SW)`$, so SW is the positive half-width in Hz.
The last sample is at (TD−1)Δt; the nominal acquisition window is TD×Δt.
The FFT length is TD×zero_fill and nominal
bin spacing 1/(NFFT Δt). Zero-filling interpolates frequency samples,
not true resolution. The FID and FFT implement

$`\displaystyle s_c(t)=\frac{1}{M}\sum_m\mathrm{Tr}\left(\rho_m(t)\sum_{i\in c}\hat{I}_{+i}\right)e^{-2\pi i f_{\mathrm{offset}}t}`$

$`\displaystyle S(f)=\Delta t\,\mathrm{FFTshift}(\mathrm{FFT}(s,NFFT))e^{-i\phi}.`$

Optional exponential apodization uses the keyword-only argument
`line_broadening=LB` (Hz), with a nonnegative finite value. The default
LB=0 leaves the spectrum unwindowed. The processed signal and FFT are

$`\displaystyle s_{\mathrm{LB}}(t)=s(t)e^{-\pi LB t}`$

$`\displaystyle S_{\mathrm{LB}}(f)=\Delta t\,\mathrm{FFTshift}(\mathrm{FFT}(s_{\mathrm{LB}},NFFT))e^{-i\phi}.`$

For an isolated exponential FID, this adds LB to the Lorentzian full
width at half maximum in the infinite-window limit. It suppresses late-time
noise and truncation ringing, but broadens lines and can obscure closely
spaced transitions. It does not change physical T2, the density matrix,
acquisition duration, or the returned raw FID. Applying the window after
receiver noise and ensemble averaging is standard processing of the
acquired signal.

```python
data = sim.readout(250, 512, line_broadening=1.0, channel="H1")
t, fid, f, spec = data

# Reprocess the same acquired signal without triggering another readout.
f2, spec2 = nmr.spectroscopy.spectrum(
    fid, t[1]-t[0], n_fft=len(f), line_broadening=2.0
)
# For ppm axes, convert the new Hz frequencies using the same carrier
# offset and channel as the original acquisition.
```

The processed FID is available directly as `data.processed_fid`; the raw
FID is `data.raw_fid`. To reprocess already acquired data,
`spectroscopy.apodize(fid, dwell_time, line_broadening=1.0)` returns a new
array. `spectrum(..., return_processed=True)` also returns the processed FID.

Receiver noise is drawn after the ensemble average:
$`\eta=\sigma(\mathcal{N}(0,1)+i\mathcal{N}(0,1))/\sqrt{2}`$.
With ppm=True, frequency is converted after restoring carrier offset:
$`\delta=\delta_{\mathrm{ref}}+10^6(f+f_{\mathrm{offset}})/f_0`$;
$`f_0=\omega_0/(2\pi)`$ is signed. Spectral axes may descend with positive γ.
Detector output is a normalized spin-coherence signal, not calibrated volts;
relative detector sensitivities, receiver gain and instrument transfer
functions are not modeled. Different species' intensities cannot be treated
as calibrated quantitative experimental intensities.

Module APIs: `spectroscopy.detection_operator(ss,channel)`,
`signal(rho,detector)`, `fid(rho,ss,dwell_time,time_domain_points,channel,carrier_offset=0)`,
`fid_ensemble(rhos,spatial_systems,dwell_time,time_domain_points,channel,carrier_offset=0)`,
`apodize(fid_signal,dwell_time,line_broadening=0.0)`,
`spectrum(fid_signal,dwell_time,n_fft=None,phase=0,*,line_broadening=0.0,return_processed=False)`,
`frequency_to_ppm(frequencies,ss,channel)`, `transitions(rho,ss,channel,carrier_offset=0)`,
`add_receiver_noise(signal,noise_std,rng)`. Transition labels represent
nominal weak-coupling lines; actual broadened/overlapped peaks need not
correspond one-to-one to labels.

## 7. Tomography

`rho_tomo = sim.tomography(spectral_width,time_domain_points)` reconstructs
a physical-scale density matrix by simulated acquisitions, without modifying
the sequence state/time/history. There are $`3^n`$ settings from I, X90, Y90
on every spin and one FID per channel per setting. The pre-rotation pulses
have physical duration and use the configured gate amplitudes. Calibration
uses $`\rho_0=\mathbb{1}/d`$ and $`(\mathbb{1}+P_k)/d`$ for each of the
$`4^n-1`$ nonidentity Pauli products. The complex measurement matrix
columns are responses relative to the identity reference:

$`\displaystyle A_k=y[(\mathbb{1}+P_k)/d]-y[\mathbb{1}/d]`$

$`\displaystyle \begin{bmatrix}\Re A\\ \Im A\end{bmatrix}c \approx\begin{bmatrix}\Re(y-y_0)\\ \Im(y-y_0)\end{bmatrix}`$

$`\displaystyle \widehat\rho=\frac{\mathbb{1}+\sum_k c_k P_k}{d}.`$

An incomplete numerical rank (least-squares rcond=1e-10) raises ValueError.
There is no maximum-likelihood positivity projection or physicality constraint;
noise/ill-conditioning can cause negative eigenvalues. The estimator uses
a shared calibration input across spatial regions. If the actual regional
states differ and correlate with their local Hamiltonians, the regional
average need not be exactly identifiable by this model. Regions with identical actual local acquisition and RF models are grouped
and their density matrices averaged before acquisition. The grouping uses
the region-specific settings, not only the original constructor flags. Receiver noise is included in actual
measurements, not the theoretical calibration.

`tomography.measurement_settings(n)`, `pauli_basis(n)`,
`acquire(rho,ss,amplitudes,time,spectral_width,time_domain_points)`,
`acquire_ensemble(rhos,spatial_systems,amplitudes,time,spectral_width,time_domain_points)`,
`measurement_matrix(ss,amplitudes,time,spectral_width,time_domain_points,spatial_systems=None)`
and `reconstruct(measurements,matrix,reference,basis)` are the module
building blocks. Full calibration grows as approximately $`4^n 3^n`$
settings times channels, points and region count, before matrix costs.
The optimized calibration constructs the linear FID response on matrix-unit
inputs in bounded batches, shares that response across Pauli calibration
states and analysis settings, and batches their physical pre-rotations.
This avoids repeating each full FID propagation for each calibration state.
The response is still large: d² × channels × time-domain points, plus the
measurement matrix with 3^n settings and d²−1 columns.

## 8. Optional histories

Use independent keys (or the matching constants):

```python
sim = nmr.Simulator(ss, gate_amplitude=50000, history={
    nmr.HISTORY.GATE: True, nmr.HISTORY.PULSE: True,
    nmr.HISTORY.STATE: True, nmr.HISTORY.HAMILTONIAN: True
})
sim.H(0)
records = sim.history["pulse"]
```

Default is all off. Each enabled key is a list; disabled keys are None.
This avoids matrix capture and history storage when history is off.
Reset/prepare clear existing histories first. State snapshots are physical
ensemble-average density matrices, not fake effective/projected states.

| Key | Data recorded |
|---|---|
| gate | Name, arguments, start/end/duration; primitive index interval [pulse_start,pulse_end) if pulse history enabled |
| pulse | Each RF, delay, gradient; operation, start/end/duration, target, angle where applicable, nominal amplitude, RF phase, carrier offset, channel and signed absolute carrier frequency (Hz); gradient strength; source=prepare when preparing |
| state | Initial thermal state and state after each primitive; operation, time, rho and preparation source when available |
| hamiltonian | Each primitive timing/parameters; first/last spatial position; endpoint matrices for H_lab, H_zeeman, H_cs, H_J, H_inhomogeneity, H_internal, H_rf, H_gradient and H_total |

Preparation pulses are tagged as preparation; they do not become logical
gate entries unless executed as a public logical gate. Genesis snapshot and
all primitive boundaries are retained, not continuous-time trajectories.
Hamiltonian histories record endpoint matrices, not one per region or the
full Liouvillian. RF H_total uses transmitter-frame offsets; internal/delay
H uses channel reference frames. A pulse record's carrier is its applied
frequency, not the resonance of every affected spin. For plots, nominal and
calibrated RF parameters must remain distinct. Spectroscopy/tomography
do not have histories by design. Changes made after reset cannot recreate
past disabled histories.

## 9. Visualization

Import the module once and call the standalone functions with your existing
simulation results:

```python
from src import visualization as vis

vis.plotmatrix(sim.rho)
vis.plot_state(sim)
vis.set_theme("dark")
vis.plot_readout(data)
```

No helper performs physical evolution, acquisition or tomography on your
behalf. All ordinary plotting functions return a Matplotlib Figure and
default to `show=True`. Set `show=False` for headless scripts or to combine
several figures before a single `plt.show()`, and use `filename="plot.png"`
(or another Matplotlib-supported extension) to save. The `theme` argument
overrides the plotting default set by `set_theme("light")` or
`set_theme("dark")`. The dashboard retains its independent theme argument.
Plots opened with the default Matplotlib show may block until closed.

Numerical helpers return dictionaries, lists and/or NumPy arrays. They do
not print or plot. All spin, gate, event and basis indices are zero-based.
Matrices follow the MSB-first spin ordering of the simulation.

### State visualization

The state helpers that accept a simulator use the ensemble-averaged
physical density matrix; where `effective=None` is supported, they
automatically use the effective matrix if a PPS reference epsilon is
available. Use `effective=False` to force physical values. For raw matrices,
pass `epsilon=sim.epsilon` only to helpers that expose that argument, or
transform the input explicitly. Plain `plotmatrix` always displays exactly
the supplied matrix. No physicality correction is applied to any matrix.

| Function | Arguments beyond the required input and common plot options | Output |
|---|---|---|
| `plotmatrix(rho)` | `title=None, limit=None` | Signed real/imaginary 3D bars; shared symmetric z-scale; limit must not clip values |
| `plot_state(sim)` | `effective=None` | Current physical/effective matrix |
| `plot_heatmap(rho)` | `title=None` | Real/imaginary 2D matrix maps |
| `plot_probabilities(sim_or_rho)` | `effective=None, epsilon=None` | Computational-basis diagonal, including negative reconstructed entries |
| `plot_bloch(sim_or_rho)` | `spins=None, effective=None, epsilon=None` | Individual reduced-state Bloch vectors |
| `plot_pauli_expectations(sim_or_rho)` | `labels=None, effective=None, epsilon=None` | Pauli expectations, e.g. labels=["XI","ZZ"]; all nonidentity products by default |
| `plot_coherences(rho)` | — | Off-diagonal magnitudes and wrapped phase; undefined phases masked |
| `compare_states(rho1, rho2)` | `labels=("State A","State B")` | Both matrices and B−A, signed heatmaps with common scale |
| `state_diagnostics(sim_or_rho)` | `effective=None, epsilon=None` | Trace, trace error, Hermiticity residual, eigenvalues, validity, purity and entropy when valid, squared Hilbert–Schmidt norm |

Pauli expectations and Bloch vectors are dimensionless. A nonphysical
effective state can have negative populations or Bloch vectors outside
the sphere; these are not silently bounded. For large spin counts, select
only the Pauli strings or spins of interest.

### Spectroscopy

Readout functions accept a `ReadoutResult`, a mapping of channel names to
results, or legacy four-item tuples (raw FID only). `channel=None` includes
all entries; set `channel="H1"` (or any supported channel) to select a
dictionary entry or label a single tuple. `ppm=True` describes an already
converted axis, placing the larger ppm value on the left; it does not
perform another conversion. It can be a mapping per channel. FID time axes
are displayed in milliseconds; the input arrays remain in seconds.

| Function | Options / meaning |
|---|---|
| `plot_readout(data)` | `view="both"`, `"fid"` or `"spectrum"`; `component="both"`, `"real"`, `"imaginary"` or `"magnitude"`; `imaginary=False` is shorthand for real only when no component is given |
| `plot_fid(data)` | FID only; same component/channel options; `pre_broadening` and `post_broadening` options |
| `plot_spectrum(data)` | Spectrum only; same component/channel/ppm options |
| `plot_fid_envelope(data)` | FID magnitude, including beat modulation; not a fitted exponential envelope |
| `plot_spectrum_phase(data)` | `threshold=.01, unwrap=False`; phase in degrees, mask bins below the selected relative magnitude |
| `compare_spectra(data1, data2)` | `labels=("Experiment A","Experiment B"), component="real"`; matching channels overlaid on supplied axes, without interpolation |
| `spectral_peaks(data)` | `prominence=.025, max_peaks=None, channel=None, ppm=False`; local magnitude maxima with complex amplitude, phase and axis position |
| `acquisition_info(data)` | `channel=None, ppm=False, spectral_width=None`; sample count, dwell, window length, last sampled time, native/FFT bin spacing, inferred zero-fill and bandwidth |
| `transition_table(ss, channel=None)` | `rho=None, carrier_offset=0`; nominal line dictionaries in Hz and ppm plus coherences if an acquisition matrix is supplied |
| `plot_transitions(ss, channel=None)` | `rho=None, carrier_offset=0, ppm=False`; nominal sticks, unit height without a supplied acquisition state or coherence magnitude with one |
| `plot_transition_diagram(ss, channel=None)` | Internal-frame basis energies and allowed single-quantum connections |

`spectral_peaks` uses magnitude prominence, not lineshape fitting. Finite
acquisition windows, overlap and uncorrected phases can create extra peaks.
A magnitude spectrum loses the sign of antiphase lines.
The default FID panel shows `processed_fid`. Use
`pre_broadening=True, post_broadening=False` for raw only, or both True for
separate panels; the spectrum always matches the stored processed result.
A legacy tuple lacks the processed FID, so requesting it raises ValueError
rather than mislabeling the raw data. Other spectral-only helpers accept
legacy tuples. A real spectrum is
not necessarily purely absorptive unless correctly phased. A transition
table is a nominal Hamiltonian interpretation, not a set of calibrated
population estimates. A single-point ppm acquisition needs explicit
spectral width to infer time metadata.

### Circuit and physical pulse history

```python
sim = nmr.Simulator(ss, gate_amplitude=50000, history={
    "gate": True, "pulse": True
})
sim.H(0)
sim.CX(0, 1)
vis.plot_circuit(sim)
vis.plot_gate_pulses(sim, 1)
vis.plot_rf_frequency(sim, reference="channel")
```

| Function | Required history | Options / meaning |
|---|---|---|
| `plot_circuit(sim)` | gate | Logical calls in execution order, not equal-time pulses |
| `plot_pulses(sim)` | pulse | Physical real-time RF channel, gradient and delay lanes; `time_range=(start,end)` in seconds |
| `plot_gate_pulses(sim, gate_index)` | gate + pulse | Linked primitive interval for a specific logical gate |
| `plot_rf_amplitude(sim)` | pulse | `channel=None, time_range=None`; commanded nutation rate in Hz |
| `plot_rf_phase(sim)` | pulse | `channel=None, time_range=None`; commanded phase in degrees |
| `plot_rf_frequency(sim)` | pulse | `reference="channel"`, `"target"` or `"absolute"`; `channel=None, time_range=None`; signed frequency in Hz |
| `plot_gradients(sim)` | pulse | `time_range=None`; recorded gradient strength in T/m |
| `plot_gate_durations(sim)` | gate | Duration of each recorded gate |
| `plot_pulse_durations(sim)` | pulse | Duration of each recorded primitive |
| `gate_table(sim)` | gate | Copies of gate dictionaries |
| `pulse_table(sim)` | pulse | Copies of pulse dictionaries enriched with signed carrier frequencies, offsets and phase in degrees |

The graph uses recorded durations, not exaggerated pulse widths. Short events
can appear as line markers at their start times, so zoom into a gate for
details. Phase and frequency are only defined during RF events. Commanded
RF parameters are not local calibrated amplitudes/phases; see the RF
inhomogeneity plot and recorded Hamiltonian for the actual local model.
Times printed in the returned tables are in seconds; physical RF phases
retain their radian values as well as derived degree values.

### State history

These functions require `history={"state": True}` at run time. The points
are recorded operation boundaries. Joining plotted markers is merely a
visual guide and does not generate intermediate physics.

| Function | Options / meaning |
|---|---|
| `plot_state_at(sim, index)` | `effective=None`; recorded snapshot, including initial state at index 0 |
| `plot_population_evolution(sim)` | `states=None, effective=None`; select basis indices or plot all |
| `plot_coherence_evolution(sim)` | `elements=None, component="both", effective=None`; choose (row,column) entries; defaults to (0,d−1) |
| `plot_bloch_trajectory(sim)` | `spins=None, effective=None`; recorded reduced Bloch vectors; start/end markers |
| `plot_purity_evolution(sim)` | `effective=None`; squared Hilbert–Schmidt norm, equal to purity for Hermitian states |
| `plot_expectation_evolution(sim, operator)` | `effective=None`; full matrix or Pauli string, e.g. "ZZ" |
| `plot_polarization_evolution(sim)` | `index=0`; population-derived PPS-equivalent epsilon, not a claim of a PPS |
| `plot_pps_preparation(sim)` | `index=None`; physical population deviations and PPS error relative to the initial most populated basis or explicitly chosen target |
| `animate_state(sim)` | `effective=None, interval=200` ms; returns FuncAnimation, not a Figure |

The effective view of history uses the simulator's final PPS epsilon as a
fixed reference for all frames. This is most meaningful after preparation.
Use `effective=False` to inspect thermal and preparation snapshots. For
PPS preparation with final bit flips, the default error trace follows the
initial anchor; set `index` to the target computational basis index to
track the target instead. Undefined errors (nonpositive polarization) are
omitted. Animations use equal playback intervals regardless of physical
event duration; saving GIF or MP4 requires the corresponding Matplotlib
animation writer (e.g. Pillow or FFmpeg).

### Hamiltonian visualization

All Hamiltonians are stored in rad/s. The functions below default to
`units="Hz"` (division by 2π); use `units="rad/s"` to keep angular units.
Static terms use the nominal system; H_lab and H_internal are in different
frames. H_total is only defined for recorded physical events.

| Function | Options / meaning |
|---|---|
| `plot_hamiltonian(sim_or_ss)` | `term="H_internal", units="Hz"`; single static matrix |
| `plot_hamiltonian_terms(sim_or_ss)` | `terms=None, units="Hz"`; separate scales for each static term so weak interactions are visible |
| `plot_hamiltonian_at(sim, index)` | `term="H_total", endpoint="first", units="Hz"`; recorded matrix for first/last spatial region |
| `plot_hamiltonian_evolution(sim)` | `term="H_total", endpoint="both", units="Hz"`; Frobenius norms in event frames, first/last endpoints |
| `plot_energy_levels(ss)` | `term="H_internal", units="Hz"`; sorted nominal eigenvalues |
| `plot_energy_evolution(sim)` | `term="H_total", endpoint="first", units="Hz"`; sorted eigenvalues at recorded events, not adiabatic eigenstate tracking |
| `plot_couplings(ss)` | Symmetric J matrix in Hz |
| `plot_coupling_graph(ss)` | Connectivity of nonzero scalar couplings, signed Hz labels |

Static terms: H_lab, H_zeeman, H_cs, H_J, H_inhomogeneity and H_internal.
Recorded events additionally contain H_rf, H_gradient and H_total.
The three event/evolution inspection functions require Hamiltonian history.
The endpoint selection is `"first"` or `"last"` except the norm plot, which
also accepts `"both"`. Event-frame energy changes can reflect changes of
reference frame, not physical energy absorption. Dense coupling graphs or
large matrix plots can be visually crowded; select individual terms or
reduce the basis size for inspection.

### Tomography visualization

```python
reference = sim.rho.copy()
reconstructed = sim.tomography(500, 32)

vis.plot_tomography(reconstructed, epsilon=sim.epsilon)
vis.compare_tomography(reference, reconstructed)
metrics = vis.tomography_diagnostics(reference, reconstructed)
```

| Function | Meaning |
|---|---|
| `plot_tomography(reconstructed)` | Signed real/imaginary bars |
| `compare_tomography(reference, reconstructed)` | Reference, reconstruction and their complex residual, common scale |
| `plot_tomography_error(reference, reconstructed)` | Difference matrix with its own scale to expose small errors |
| `tomography_diagnostics(reference, reconstructed)` | Individual state diagnostics, Frobenius residual, relative deviation error, maximum element error, squared Uhlmann fidelity and trace distance when both states are valid |

All four functions accept `epsilon=None`. Supplying a nonzero physical PPS
reference epsilon transforms both matrices to effective states consistently.
Save the actual reference immediately before tomography. Physical-state
fidelity can be near one simply because the thermal states are close to the
identity; compare deviation-relative error or explicitly inspect the
effective matrix instead. The diagnostic returns None for fidelity and
trace distance when either matrix is nonphysical; it never performs
positivity projection. The deviation-relative error is undefined for a
maximally mixed reference, so it is returned as None.

### Spatial sample, relaxation and noise

These functions use the current spatial ensemble (not spatially resolved
history). No extra history is required. The local quantities are normalized
spin observables, not experimentally calibrated magnetization.

| Function | Options / meaning |
|---|---|
| `plot_field_inhomogeneity(sim)` | Local B0 deviation relative to the nominal system, μT against sample position in mm |
| `plot_rf_inhomogeneity(sim)` | Local multiplier including each channel's nominal RF amplitude calibration |
| `plot_spatial_magnetization(sim)` | `spins=None, effective=False`; local X, Y, Z expectations |
| `plot_spatial_phase(sim)` | `element=None, effective=False`; magnitude and phase of one matrix entry, default (0,d−1) |
| `plot_ensemble_state(sim)` | `elements=None, component="both", effective=False`; selected matrix entries, defaults to (0,d−1) |
| `plot_relaxation(ss)` | `duration=None, points=400`; illustrative isolated-spin normalized T1 recovery and T2 decay, not simulated measurement data |
| `system_info(ss)` | Dictionary of species, couplings, shifts, fields, relaxation, frequencies, evolution mode |
| `noise_info(sim)` | Dictionary of inhomogeneity, calibration, receiver noise, spatial settings, gradient and relaxation parameters |

For an inhomogeneous experiment, specify the spatial grid sufficiently
finely for the phase variation imposed by the largest gradient moment.
The default adaptive grid is based on configured preparation/observation
gradient parameters, not arbitrary larger custom pulses.

### Original dashboard

```python
reference = sim.rho.copy()
t_ref = sim.time
rho_tomo = sim.tomography(500, 32)
sim.observation_block(channel="H1")
rho_acq = sim.rho.copy()
result = sim.readout(500, 256, zero_fill=4, channel="H1")
vis.dashboard(
    sim, readout=result, rho=reference, tomography_result=rho_tomo,
    acquisition_rho=rho_acq, reference_time=t_ref,
    observation_start=t_ref, observation_end=sim.time,
    channel="H1", spectral_width=500,
    filename="nmr_workbench.html", theme="dark"
)
```

This example assumes H1 is a configured channel. `dashboard()` returns an
absolute Path. Its API and existing offline HTML template are unchanged.
For experiments on multiple independent copies, pass a readout dictionary
and matching per-channel acquisition-state/metadata dictionaries. The
single simulator's history and time markers describe only that simulator,
not all independent copies. `open_browser=False` exports without opening
a browser. Keep `src/workbench.html` as the unrendered template next to
`visualization.py`; never overwrite it.

Disabled history views in the workbench explain which setting to enable.
Standalone history-dependent functions raise a descriptive ValueError for
missing or empty history. Spectroscopy and tomography never require
history, and disabled data are never reconstructed or synthesized.

## 10. Capacity and known limitations

### What limits the model?

- **Spin count:** the current implementation does not branch on a maximum
  number of homonuclear spins. There is no universal maximum reliable spin
  count. Successful evolution of a spin system does not by itself establish
  individually addressable quantum control.
- **Same-species selectivity:** a hard pulse covers closely separated
  resonances. Frequency selectivity depends on the RF strength relative to
  resonance separation and coupling. Longer weak pulses increase relaxation
  and J-evolution effects; no universal selectivity guarantee is implied.
- **Spectral resolution/PPS:** graph connectivity depends on transition
  separation, γ, J, shifts and RF amplitude. Degenerate/near-degenerate
  transitions may be impossible for the preparation algorithm to isolate.
  Finite pulse budget, relaxation, spatial discretization or final anchor
  flips may cause failure. Nonconvergence within a pulse budget is not proof
  that no other preparation sequence is possible.
- **Tomography:** enough independent measurements and stable calibration
  are required. Equivalent spins may be rank-deficient. Spatially
  correlated inputs, noise and limited acquisition windows can bias the
  reconstruction. No positivity-constrained fit is implemented.
- **Physical scope:** weakly coupled, spin-1/2, rectangular RF, one-dimensional
  static sample model, local T1/T2, no strong-coupling transverse J terms,
  cross-relaxation, exchange, molecular diffusion, hardware pulse shaping,
  colored/drifting noise or calibrated receiver response.
- **Input guards:** positive finite gate/rotation amplitudes, acquisition widths,
  positive integer sample counts and zero-fill, finite pulse parameters,
  nonnegative durations, PPS tolerances/budgets and recognized Boolean history
  flags are checked at the public entry points. Signed gradient moments and
  manual physical RF parameters are allowed. Non-None reset rho/epsilon are
  rejected. This is not exhaustive validation of arbitrary internal matrices
  or post-construction mutations.
- **Memory/runtime:** d=2^n, M region matrices require M d² complex entries,
  and one dense augmented Lindblad matrix requires (4^n+1)² complex entries.
  Its exponentiation requires additional matrices and approximately cubic
  dense arithmetic. History and HTML also grow with the number of events
  and density/Hamiltonian matrix sizes.

| n | d | Augmented dimension | One complex128 augmented matrix |
|---:|---:|---:|---:|
| 2 | 4 | 17 | 4.5 KiB |
| 3 | 8 | 65 | 66.0 KiB |
| 4 | 16 | 257 | 1.01 MiB |
| 5 | 32 | 1025 | 16.03 MiB |
| 6 | 64 | 4097 | 256.13 MiB |
| 7 | 128 | 16385 | 4.00 GiB |

These are lower bounds for one array, not peak-memory measurements.
FID acquisition groups regions with identical free-evolution and detector
parameters and averages their density matrices before acquisition. This uses
the linearity of each local evolution map and detector expectation and is
not an approximation. Distinct acquisition models are still propagated
separately. Each local dwell propagator is prepared once and reused for the
entire FID; multiple detectors use the same propagated state. Sparse and
matrix-free action methods still evaluate the action for each dwell. Long
acquisitions with distinct B0 models can remain slow. B1-only variation does not alter the free-evolution Hamiltonian,
although it changes the regional states before acquisition.
The workbench itself is an exporter/viewer, not a physics solver. No finite
suite can establish agreement with every experimental sample. Match
actual experimental parameters and compare measured spectra before claiming
instrument-level realism.


### Benchmarking and computational limits

Compare physical-scale density deviations, complex FIDs and processed
spectra with the same parameters, spatial grid, excitation and acquisition
settings. Pure-state fidelity alone is not adequate to assess a physical
thermal NMR model. For timing, disable unnecessary history/plots, distinguish
cold map construction from warm application, and report solver, spin count,
spatial grid, acquisition size and threading. The heavy examples demonstrate
scalability of selected experiments, not a bound on selective control.
The CPU solvers can evolve substantially larger spin systems than dense
Liouville exponentiation alone, but tomography, pulse selectivity, PPS
connectivity and spatial resolution remain independent limitations.
