# Short tutorial

[README](README.md) · [Physics and API reference](DOCUMENTATION.md)

Run the examples as modules from the repository root. The standalone plotting
functions show figures by default. Close a figure to continue to the next one.

## 1. Thermal excitation and spectroscopy

```python
import numpy as np
import src as nmr
from src import visualization as vis

ss = nmr.SpinSystem("H1", 9.4, [4.7], T1=2.0, T2=0.12)
sim = nmr.Simulator(ss, gate_amplitude=20000, spatial_points=1)
sim.rotation_pulse(0, np.pi / 2, 20000, phase=np.pi / 2)

data = sim.readout(250, 512, zero_fill=4, channel="H1")
vis.plot_readout(data)
vis.plot_fid(data)
vis.plot_spectrum(data, component="real")
```

Run `python -m examples.clean.single_spin` for a ppm spectrum. The FID and spectrum
are returned together; `readout()` does not apply a pulse or advance the
simulator. The duration is TD/(2 × spectral_width); zero-filling changes FFT
sampling, not acquisition duration or physical resolution. Pass `ppm=True`
to the plot only when the frequency axis is already in ppm.

## 2. Physical PPS and Bell-state observation

```python
from copy import deepcopy

ss = nmr.SpinSystem(["H1", "C13"], 9.4, [8.02, 79.19],
                    T1=[9.9, 18.5], T2=[3.3, 0.3])
ss.add_coupling(0, 1, 215)
sim = nmr.Simulator(ss, gate_amplitude=50000, gradient_strength=0.05)
sim.prepare("00")
sim.H(0)
sim.CX(0, 1)
vis.plot_state(sim)

proton = deepcopy(sim)
carbon = deepcopy(sim)
proton.observation_block(channel="H1")
carbon.observation_block(channel="C13")
data = {
    "H1": proton.readout(150, 5120, channel="H1"),
    "C13": carbon.readout(150, 512, channel="C13", zero_fill=4),
}
vis.plot_readout(data)
```

The selective observation pulses turn longitudinal two-spin correlations into
single-quantum antiphase signals. Both channels should exhibit doublets with
nominal separation J. Applying observation pulses to both channels in the
same experiment can instead convert ZZ correlations into multiple-quantum
terms. Antiphase spectra alone do not prove Bell-state coherences.

PPS is prepared using physical pulses and gradients. For reliable results,
check spatial convergence and PPS error. The example uses an automatically
sampled reduced gradient moment. The nominal peaks at ±107.5 Hz fit inside
the ±150 Hz window. The proton acquisition is 17.07 s and carbon 1.71 s,
both greater than five T2. A Bell-state antiphase FID includes J-induced
oscillation, so use `vis.plot_fid_envelope(data)` to inspect its magnitude.
This is not an exponential fit.

## 3. Optional line broadening

```python
data = proton.readout(
    150, 5120, channel="H1", line_broadening=0.2
)
vis.plot_readout(data)
```

LB is in Hz. This applies an exponential window to the FID before the FFT,
which reduces truncation ringing and late-time noise at the cost of broader
peaks. Both arrays are retained in the readout; physical T2 stays unchanged.
To show the raw FID and windowed FID in separate panels, use:

```python
vis.plot_readout(data, pre_broadening=True, post_broadening=True)
raw, processed = data.raw_fid, data.processed_fid
```

No second line-broadening parameter or readout is required.
To compare processing on identical noisy data, run
`python -m examples.noisy.line_broadening`.

## 4. Tomography

```python
reference = sim.rho.copy()
reconstructed = sim.tomography(500, 32)
vis.plot_tomography(reconstructed, epsilon=sim.epsilon)
vis.compare_tomography(reference, reconstructed, epsilon=sim.epsilon)
print(vis.tomography_diagnostics(reference, reconstructed))
```

Always save the reference at the tomography time, before observation.
Tomography reconstructs the physical density matrix from calibrated FIDs.
Providing epsilon removes the PPS identity background for visualization;
this does not make the underlying sample a pure quantum state. Effective or
noisy reconstructed matrices may be nonpositive; visualization does not clip
or project them. Inhomogeneous tomography is substantially slower because it
runs acquisitions across spatial regions.

The smaller `examples.clean.tomography` experiment is useful for learning the API.

## 5. Inspect gates, pulses and recorded states

```python
sim = nmr.Simulator(ss, gate_amplitude=50000, spatial_points=1,
                    history={"gate": True, "pulse": True,
                             "state": True, "hamiltonian": True})
sim.H(0)
sim.CX(0, 1)

vis.plot_circuit(sim)
vis.plot_gate_pulses(sim, 1)
vis.plot_rf_frequency(sim)
vis.plot_population_evolution(sim, effective=False)
vis.plot_hamiltonian_at(sim, 0)
```

This thermal-state example shows physical gate sequences, not a pure-state
circuit. Gate indices and event indices are zero-based. Use only the history
types needed by your analysis; no readout or tomography history is recorded.
For long sequences, pass a time range in seconds to the pulse graph.

## 6. Observe noise and spatial behaviour

Run `examples.clean.homonuclear_selectivity`, `examples.clean.gradient_echo` and
`examples.noisy.noisy_readout`. Compare hard and narrow-band RF, observe spatial
coherence phase through opposite gradient moments, and inspect B0/B1
variation and spectra. Spatial field and RF variation are linear profiles,
not Gaussian distributions. Receiver noise is complex Gaussian. The clean examples retain physical
relaxation while omitting additional field/RF errors and receiver noise.
The noisy Bell example (`python -m examples.noisy.bell_state`) includes
RF errors and B1 variation, independent receiver-noise streams and gentle
line broadening. Its acquisition model remains homogeneous, permitting
exact ensemble averaging before free evolution.

## 7. Plotting, saving and the optional workbench

```python
vis.set_theme("dark")
vis.plotmatrix(sim.rho)                     # Shows immediately
vis.plot_heatmap(sim.rho, filename="rho.png", show=False)
vis.dashboard(sim, filename="nmr_workbench.html")
```

For multiple figures in the same script, use `show=False` to build them
without opening blocking windows, then call `matplotlib.pyplot.show()` once.
The dashboard retains its own dark/light setting and does not perform
additional physical evolution. Pass explicit readout arrays, acquisition
states and tomography results when displaying those views.



## 8. Larger experiments and optional CUDA

The default exact Lindblad mode uses automatic solver selection. Choose an
explicit solver when investigating performance:

```python
ss = nmr.SpinSystem("H1", 9.4, [1, 30, 60, 90, 120], T1=6, T2=0.5, lindblad_solver=nmr.LINDBLAD_SOLVER.SPARSE, device=nmr.DEVICE.CPU)
sim = nmr.Simulator(ss, gate_amplitude=50000, spatial_points=1)
sim.rotation_pulse(0, np.pi/2, 50000)
sim.delay(0.001)
data = sim.readout(25000, 1024, channel="H1")
vis.plot_readout(data)
```

This is a thermal five-spin pulse experiment, not a demonstration that all
five proton spins can be individually controlled. Choose acquisition bandwidth
to cover the chemical-shift and coupling range.

`AUTO` chooses dense for small systems, block propagation for diagonal
Hamiltonians, and sparse/matrix-free exponential action for suitable larger
systems. Explicit `BLOCK` cannot execute transverse RF pulses. For a
compatible NVIDIA system, install the optional CuPy wheel for its CUDA
version and set `device=nmr.DEVICE.CUDA`; sparse/matrix-free methods still
run on CPU. Try the CPU version first, and compare on your own hardware.

For large ensembles, use only the history categories you need; otherwise
leave `history=None`. Identical local models use exact batch/average
shortcuts; distinct B0/B1 conditions remain separate where physically
required. Use the examples below to explore the scaling:

- `python -m examples.heavy.large_spatial_bell`
- `python -m examples.heavy.noisy_tomography`
- `python -m examples.heavy.four_spin_tomography`
- `python -m examples.heavy.six_spin_spectroscopy`
- `python -m examples.heavy.solver_comparison`
- `python -m examples.heavy.gpu_validation`

For controlled cold-cache comparisons, call
`nmr.evolution.clear_propagator_cache()` before starting a timer. Do not
interpret the simulator's physical evolution time as wall-clock runtime.
