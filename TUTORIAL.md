# Learn the NMR QIP Simulator

[README](README.md) · [API and physics reference](DOCUMENTATION.md)

This is a practical, code-first guide. You will first acquire a simple NMR
spectrum, then control spins with physical pulses, and finally execute quantum
circuits and interpret their spectroscopic output.

Run every command from the repository root. Read each example, change one
parameter and run it again. The examples are independent programs; you do
not need to run them in sequence before starting a later one.

## 1. First NMR experiment

```bash
python -m examples.thermal_equilibrium
```

The core code is:

```python
import src as nmr

ss = nmr.SpinSystem("H1", 9.4, [4.7], 2, 0.6,
                    evolution_mode="exponential")
sim = nmr.Simulator(ss, initialization="thermal")

times, fid, frequencies, spectrum = sim.readout(
    100, 1024, 2, ppm=True, excite=True
)
nmr.visualization.dashboard(sim, filename="results/first.html")
```

- There is one proton at 4.7 ppm in a 9.4 T field.
- The density matrix initially represents thermal equilibrium, with nearly
  equal basis populations and a small longitudinal population imbalance.
- `excite=True` rotates that imbalance into transverse magnetization on
  a copy of the state. The physical equilibrium state stays unchanged.
- The FID decays; the spectrum contains an approximately Lorentzian peak
  centered at 4.7 ppm on the referenced ppm axis.

**Try:** change `T2` from 0.6 s to 0.2 s. The FID should decay faster and the
line should become broader. Then change `excite=True` to `False`: the
thermal system has no appreciable transverse coherence to detect.

## 2. Coupling and channels

```bash
python -m examples.j_spectroscopy
python -m examples.heteronuclear_spectroscopy
```

J-coupling splits the resonance of a spin according to the state of its
coupling partner. For two weakly coupled spins, each doublet has spacing
$|J|$. The homonuclear example has two proton resonances on **one** receiver
channel. Two distinct nuclear species have separate RF and receiver channels,
each with a different reference frequency.

```python
import src as nmr

ss = nmr.SpinSystem(["H1", "C13"], 9.4, [8.02, 79.19],
                    T1=[9.9, 18.5], T2=[3.3, 0.3],
                    evolution_mode="exponential")
ss.add_coupling(0, 1, 215)
sim = nmr.Simulator(ss)

readouts = sim.readout(500, 2048, 2, excite=True)
print(readouts.keys())  # H1 and C13
t_h, fid_h, f_h, s_h = readouts["H1"]
t_c, fid_c, f_c, s_c = readouts["C13"]

nmr.visualization.dashboard(sim, filename="results/pair.html")
```

These values are illustrative and should not be treated as a calibrated
molecular sample. In Spectroscopy, inspect the two separate channels.
With the Hz axis centered at the species reference, expect nominal lines
at −107.5 and +107.5 Hz on each channel. The C13 line is broader because
this example gives it a shorter T2.

**Try:** remove the coupling by replacing 215 with 0. Each doublet collapses
to a single unsplit line. The FID can still be acquired, but individual
conditional population differences cannot be reconstructed from coincident
lines.

## 3. Apply pulses yourself

```bash
python -m examples.selective_excitation
python -m examples.off_resonance_excitation
```

Use a logical rotation when your goal is a spin operation:

```python
import numpy as np

sim.RY(np.pi / 2, target=0)
```

Use a direct RF pulse when your goal is a specific experimental pulse
(amplitude, duration, RF phase and carrier):

```python
# H1, positive gamma, nominal 90-degree Y pulse.
sim.apply_pulse(100, 0.0025, phase=-np.pi / 2,
                channel="H1")
```

These two snippets are alternatives to execute on a freshly initialized
compatible state, not consecutive pulses. The controlled RF pulse here is
a raw pulse directed at the whole H1 channel. It need not be equivalent
to a selective gate when several protons share that channel.

After either excitation, call `sim.readout(500, 1024, 2)` without
`excite=True` to detect the transverse state you have already prepared.
Use the Pulse sequence tab to inspect the difference between nominal gate
rotation and the physical pulse sequence.

**Try:** change the RF carrier offset in the off-resonance example and
compare the initial FID magnitude. The full Hamiltonian during a detuned
pulse changes the effective axis of rotation.

## 4. Add time and relaxation

```bash
python -m examples.inversion_recovery
python -m examples.t2_relaxation
python -m examples.spin_echo
```

A delay is physical free evolution; it is not merely a program wait.

- **Inversion recovery:** X inverts longitudinal magnetization; `delay(t)`
  lets it recover. An independent 90° readout shows negative or positive
  signed initial FID, depending on the recovery time.
- **T2 relaxation:** compare the same excitation under unitary, exponential
  and Lindblad modes. For an isolated on-resonance spin, the envelope at T2
  should be approximately 0.368 times its initial amplitude in the two
  relaxing modes; unitary mode has no intrinsic decay.
- **Spin echo:** a 180° pulse between equal delays reverses static chemical
  shift evolution but does not remove intrinsic relaxation.

**Try:** change `tau` in the echo example and compare the phase or Bloch
vectors with and without refocusing.

## 5. Prepare a computational state

```bash
python -m examples.pseudo_pure
```

Choose your initialization based on what you want to learn:

```python
# Idealized direct pseudo-pure initialization for quantum circuits
sim = nmr.Simulator(ss, initialization="pps", bitstring="00")

# Alternatively simulate physical temporal averaging starting from thermal
physical = nmr.Simulator(ss, initialization="thermal")
physical.prepare("00")
```

Here `ss` is the two-spin system from section 2. Both represent low-polarization
ensembles, not a collection of perfectly pure two-qubit states. Direct
initialization skips preparation pulses; temporal averaging simulates them
and can introduce preparation errors.

Inspect the two matrices in the dashboard:
- Physical density matrix: the normalized ensemble state.
- Effective density matrix: the polarization-rescaled representation,
  approximately $|00\rangle\langle00|$ for a well-prepared PPS.

The effective matrix of a general thermal state need not be physical. This is
why the simulator does not automatically treat every diagonal as probabilities.

## 6. Run an actual quantum circuit

```bash
python -m examples.quantum_gates
python -m examples.bell_state
```

Create a file in the repository root, or replace the experiment body in
`main.py` with:

```python
import numpy as np
import src as nmr

ss = nmr.SpinSystem(["H1", "C13"], 9.4, [8.02, 79.19],
                    T1=9.9, T2=3.3, evolution_mode="unitary")
ss.add_coupling(0, 1, 215)

sim = nmr.Simulator(ss, initialization="pps", bitstring="00")

sim.H(0)
sim.CX(0, 1)

# Simulated circuit output (the quantum state is still here).
print(sim.rho_eff)
print(sim.probabilities())

# Ideal-reference Bell overlap for this effective state.
bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
print("Effective Bell overlap:", np.vdot(bell, sim.rho_eff @ bell).real)

# Detect all channels independently, preserving the logical output.
sim.readout(500, 1024, 2, excite=True)
nmr.visualization.dashboard(sim, filename="results/bell.html")
```

The intended output is $|\Phi^+\rangle=(|00\rangle+|11\rangle)/\sqrt2$,
with basis populations 0.5, 0, 0, 0.5. Small deviations are expected even
in the unitary mode because the RF pulses are finite and coupling evolution
continues during them.

The dashboard provides several complementary views:

1. **Overview:** look at the computed logical populations and NMR population
   estimate.
2. **Quantum circuit:** inspect the H and CX logical gates.
3. **Pulse sequence:** expand the finite RF pulses and delays used to realize
   them, including separate readout branches.
4. **Spectroscopy:** examine both H1 and C13 full FIDs and spectra.
5. **Quantum state:** inspect the real and imaginary parts of the effective
   state, especially the off-diagonal Bell coherence.
6. **Hamiltonians:** select a pulse event to inspect its Hamiltonian terms.

Do not use a manual `sim.RY(np.pi/2)` after the circuit unless you intend
to change that logical state. `excite=True` creates the necessary experimental
readout branch instead.

## 7. Read the Bell-state spectrometer output

In the tested unitary Bell example above, the computed and fitted populations
were approximately:

| State | Computed (%) | FID estimate (%) |
| --- | ---: | ---: |
| 00 | 50.427 | 50.427 |
| 01 | 0.003 | 0.004 |
| 10 | 0.002 | 0.002 |
| 11 | 49.567 | 49.567 |

Rounded values are shown; the exact numerical results depend on the parameters
and implementation. The two species have conditional lines with different
signed amplitudes. The H1 transitions compare populations 00–10 and 01–11;
the C13 transitions compare 00–01 and 10–11. With an independent Y readout of
each channel, the ideal Bell populations give approximately +0.5 and −0.5
for each pair of population differences. Thus the two opposing lines
contain useful information even if their summed initial transverse
magnetization cancels.

The dashboard uses calibrated complex FID amplitudes rather than just reading
a peak height. It solves the differences and normalization to estimate the
basis populations. The equations and limitations are in
[the reference](DOCUMENTATION.md#spectroscopic-interpretation).

**Important:** the same populations occur in an incoherent 50/50 mixture of
00 and 11. The population spectra cannot by themselves certify the Bell
coherence. The effective matrix and Bell overlap are computed internal-state
diagnostics, not experimentally reconstructed full tomography. Likewise,
synthetic shots are probability samples, not physical NMR measurement events.

Try the same circuit under `"exponential"` and `"lindblad"`. Changing
relaxation can alter the logical state as well as the FID. If population
reconstruction is rejected because the lines overlap or the fit is
inadequate, inspect the spectra and computed state instead.

## 8. Extend to three spins (optional)

```bash
python -m examples.ghz_state
python -m examples.coherent_teleportation
```

The GHZ example applies H and two CX gates to prepare
$(|000\rangle+|111\rangle)/\sqrt2$ in an illustrative three-species system.
All three spectra are acquired separately.

The coherent teleportation example prepares an input state, creates an
entangled resource, transforms the Bell basis and applies controlled
corrections. It calculates the receiver's reduced effective density matrix
and acquires its FID. This is a coherent circuit equivalent, not an
implementation of classical feed-forward or mid-circuit measurement.

## 9. Make your own experiment

The standard workflow is:

```python
import src as nmr

ss = nmr.SpinSystem(["H1", "C13"], 9.4, [0, 0], 10, 3,
                    evolution_mode="unitary")
ss.add_coupling(0, 1, 215)

sim = nmr.Simulator(ss, initialization="pps", bitstring="00")

sim.X(0)
# Change the gate sequence to investigate another circuit.

sim.readout(500, 1024, 2, excite=True)
nmr.visualization.dashboard(sim)
```

Change the example system and sequence to match your experiment. Use `excite=False` for direct detection
of pre-existing transverse coherence. See [DOCUMENTATION.md](DOCUMENTATION.md)
for the exact API, mathematical conventions, replay and acquisition parameters.
