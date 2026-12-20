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
    evolution_mode="lindblad", split_step=1e-3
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
with a dense matrix exponential.

$`\displaystyle \dot\rho=-i[H,\rho]+\sum_l\left(L_l\rho L_l^\dagger-\tfrac{1}{2} \{L_l^\dagger L_l,\rho\}\right).`$

Let $`R_1=1/T_1`$, $`R_2=1/T_2`$,
$`R_\phi=R_2-R_1/2`$. For each spin use its signed local resonance
$`w_i=\omega_i+\omega_{\mathrm{inh,i}}`$ and
$`p_{0i}=[1+e^{\beta\hbar w_i}]^{-1},p_{1i}=1-p_{0i}`$:

$`\displaystyle L_+=\sqrt{R_1p_0}\hat{I}_+,\quad L_-=\sqrt{R_1p_1}\hat{I}_-,\quad L_\phi=\sqrt{2R_\phi}\hat{I}_z.`$

The implementation propagates the deviation
$`D=\rho-\operatorname{Tr}(\rho)\mathbb{1}/d`$ and an appended trace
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

Module APIs: `evolution.propagator(H,t)`, `apply_unitary(rho,U)`,
`relaxation_operators(ss)`, `evolve_relaxation(rho,H,t,ss)`,
`exponential_relaxation(rho,t,ss)`, `evolve(rho,H,t,ss)`.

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
Use positive finite amplitudes/durations and valid indices even where the
current code lacks complete guards.

| Spatial/noise parameter | Meaning |
|---|---|
| `sample_length` | Sample extent L in m; default 0.01 |
| `spatial_points` | Number of equally weighted midpoint regions M; automatic if None |
| `gradient_strength`, `gradient_duration` | Default observation/preparation gradient G (T/m), duration (s) |
| `field_inhomogeneity` | Peak-to-peak linear B0 span in T across the nominal sample |
| `rf_inhomogeneity` | Peak-to-peak fractional linear RF scale span; 0 ≤ value < 2 |
| `receiver_noise` | Complex Gaussian noise RMS in native signal units; default zero |
| `seed` | NumPy random seed for readout/tomography receiver noise |
| `history` | Optional dict of any enabled history keys |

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
Only `"thermal"` and `"pps"` are supported. The current unused `rho` and
`epsilon` arguments to reset do **not** implement custom-state initialization.
There is no `"pure"` or `"custom"` simulator mode.

$`\displaystyle \rho_{\mathrm{th}}=\frac{e^{-\beta\hbar H_{\mathrm{lab}}}} {\operatorname{Tr}(e^{-\beta\hbar H_{\mathrm{lab}}})}`$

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

```python
rho_ref = sim.rho.copy()
t_ref = sim.time
sim.observation_block()
rho_acq = sim.rho.copy()
result = sim.readout(
    spectral_width=1500, time_domain_points=128, zero_fill=4,
    phase=0, carrier_offset=0, ppm=False, channel=None
)
```

`readout()` does **not** excite the sample, alter density matrices, advance the
sequence clock, or create histories. It does advance its receiver-noise RNG
when noise is enabled. With one channel it returns a tuple
`(times,fid,frequencies,spectrum)`; with several and channel=None it returns
a dictionary mapping species to tuples; a named channel returns only its tuple.

The convention in the current implementation is
$`\Delta t=1/(2\,SW)`$, so SW is the positive half-width in Hz.
Acquisition duration is (TD−1)Δt; the FFT length is TD×zero_fill and nominal
bin spacing 1/(NFFT Δt). Zero-filling interpolates frequency samples,
not true resolution. The FID and FFT implement

$`\displaystyle s_c(t)=\frac{1}{M}\sum_m\operatorname{Tr}\left(\rho_m(t)\sum_{i\in c}\hat{I}_{+i}\right)e^{-2\pi i f_{\mathrm{offset}}t}`$

$`\displaystyle S(f)=\Delta t\,\mathrm{FFTshift}(\mathrm{FFT}(s,NFFT))e^{-i\phi}.`$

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
`spectrum(fid_signal,dwell_time,n_fft=None,phase=0)`,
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
average need not be exactly identifiable by this model. With zero configured
field/RF inhomogeneity it acquires from the average state, which is valid
for identical local acquisition maps. Receiver noise is included in actual
measurements, not the theoretical calibration.

`tomography.measurement_settings(n)`, `pauli_basis(n)`,
`acquire(rho,ss,amplitudes,time,spectral_width,time_domain_points)`,
`acquire_ensemble(rhos,spatial_systems,amplitudes,time,spectral_width,time_domain_points)`,
`measurement_matrix(ss,amplitudes,time,spectral_width,time_domain_points,spatial_systems=None)`
and `reconstruct(measurements,matrix,reference,basis)` are the module
building blocks. Full calibration grows as approximately $`4^n 3^n`$
settings times channels, points and region count, before matrix costs.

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

```python
reference = sim.rho.copy()
t_ref = sim.time
rho_tomo = sim.tomography(1500, 32)
sim.observation_block()
acq = sim.rho.copy()
result = sim.readout(1500, 128, zero_fill=8)
nmr.visualization.dashboard(
    sim, readout=result, rho=reference, tomography_result=rho_tomo,
    acquisition_rho=acq, reference_time=t_ref,
    observation_start=t_ref, observation_end=sim.time,
    spectral_width=1500, ppm=False, phase=0, carrier_offset=0,
    filename="nmr_workbench.html", theme="dark", open_browser=True
)
```

`dashboard()` returns an absolute Path. All computations above precede
export. If no readout/tomography/reference is supplied the viewer does not
generate one. Provide the real metadata matching each acquisition; channel
can be specified for a single tuple, separate per-channel values can be
passed as mappings. The generated HTML embeds the data and JavaScript for
offline viewing, with dark/light mode and accent colors. Keep
`src/workbench.html` as the unrendered template beside `visualization.py`.
Do not overwrite that template. Disabled history views display their
enable-history messages; spectral and tomography views require their
respective input data independently of history flags. The matrices in the
overview distinguish captured simulated and reconstructed state, physical
and effective state when ε is available.

For a direct Python plot:

```python
fig = nmr.visualization.plotmatrix(sim.rho, title="Physical density matrix",
                                   theme="dark", filename="rho.png", show=False)
```

The function returns a Matplotlib Figure, with real/imaginary signed bars
and common zero-centered scale. Use `limit` for an explicit symmetric
scale that does not clip the plotted matrix. Close the figure when done.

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
- **Input guards:** current code does not comprehensively reject invalid
  amplitude, spectral width, sample/acquisition settings, or unknown history
  keys. Pass finite positive amplitudes, widths, TD, FFT length and intended
  history flags; avoid relying on invalid-input behavior. Reset's rho/epsilon
  are unused.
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

These are lower bounds for one array, not peak-memory measurements. FID
currently evolves each sample at every dwell; without caching, identical
region Hamiltonians and dwell propagators are repeatedly computed. Exact
Lindblad with 401 spatial points and many FID samples is therefore slow.
The workbench itself is an exporter/viewer, not a physics solver. No finite
suite can establish agreement with every experimental sample. Match
actual experimental parameters and compare measured spectra before claiming
instrument-level realism.
