# EMEPy in a Simphony circuit

Use the compact model for lab circuits. It retains the EMEPy propagation, junctions and periodic doubling, and exposes the entire device to Simphony as a component. Simphony supplies coherent input lasers and power detectors. Its [circuit tutorial](https://simphonyphotonics.readthedocs.io/en/latest/tutorials/intro.html) uses SAX to connect components.

## Install

From this development checkout, use a fresh Python 3.11 environment. The final command enables 64-bit arithmetic for the examples and accuracy tests.

```bash
python -m pip install -c validation/simphony_requirements.txt '.[simphony,test]'
python -m pip check
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu
```

The optional extra selects [Simphony 0.7.3](https://pypi.org/project/simphony/0.7.3/), SAX 0.14.2 and JAX CPU 0.4.38. Keep the MEOW 0.16 reference environment separate. Simphony requires SAX below 0.15, while that MEOW release requires at least 0.16.12. The compact EMEPy model can be exported as NumPy data without importing any of these dependencies. The simulation and section-circuit routes require JAX on supported hardware.

## Run the device

```python
from emepy import EME, Layer, MSEMpy

wl = 1.55  # micrometers
device = EME([Layer(MSEMpy(wl, .5, .22, mesh=48), 1, wl, 2.)])
sim = device.classical_sim()
sim.add_laser("left0", power=1.0)  # mW
sim.add_detector(["left0", "right0"])
result = sim.run()
print(result.sdict["right0"])            # complex output amplitude
print(result.detectors["right0"].power)  # mW
```

For an existing network, use `network = device.propagate()` and `model = network.to_simphony()`. This is the fastest way to export a solved result. The convenience method `device.to_simphony()` first checks the solver inputs and recomputes if required. Each model is a snapshot. Export again after changing the device. A monitor's internal sources are excluded from the circuit S matrix.

To use two copies of the same single-mode device in a larger circuit, continue with the following code.

```python
import sax
from simphony.classical import ClassicalSim

circuit, info = sax.circuit(
    netlist={
        "instances": {"a": "guide", "b": "guide"},
        "connections": {"a,right0": "b,left0"},
        "ports": {"input": "a,left0", "output": "b,right0"},
    },
    models={"guide": device.to_simphony()},
    backend="fg",
)
experiment = ClassicalSim(ckt=circuit, wl=[wl])
experiment.add_laser("input")
experiment.add_detector("output")
print(experiment.run().detectors["output"].power)
```

Use matching modal bases and reference planes at the connection. A direct circuit connection identifies two amplitudes. It does not compute a new electromagnetic junction between different cross sections.

Each retained mode is a separate port, such as `left0`, `left1` or `right0`. The Simphony 0.7 detector lookup is `S[output, input]`. All ordered entries are exported, including reflections. EMEPy's [SAX 0.18 layout example](layout.md) uses a different dictionary convention. Do not feed its `named_s` output directly into this Simphony adapter.

A single-wavelength result is valid only at the solved wavelength. For a sweep, compute aligned port data with `emepy.sweeps.wavelength_sweep(factory, wavelengths)`, then call `emepy.simphony.sampled_model(wavelengths, S, port_names)`. Supply positive increasing wavelengths in µm and complex arrays of shape (number of wavelengths, outgoing ports, incoming ports). The callable interpolates real and imaginary parts linearly within the sampled band. Resolve phase variation and narrow resonances in the samples. NumPy out-of-band requests raise, and JAX values outside the band yield NaNs. The JAX model supports differentiation through interpolation only. There is no gradient through the finite-difference solver.

## Explicit section circuits

For comparison, `device.classical_sim(sections=True, backend="fg")` constructs a SAX circuit with separate components for every uniform section and junction. Choose `backend="klu"` for the sparse alternative. `device.to_simphony(sections=True, backend="klu")` returns that circuit directly. Use the compact route for a nonzero mode buffer. The explicit circuit expands every period and uses SAX's numerical safeguards. Check the EMEPy diagnostics separately. Neither representation resolves the [known grating or taper convergence problems](validation.md).

## Local performance

The native test used a 20-period grating with two sections per period, one mode, a 48 × 48 grid and one BLAS thread on the Xeon E5520. The comparison is about runtime. The grating's transmitted power is sensitive to the interface approximation.

| Native operation | Median |
|---|---:|
| Construct and solve from scratch | 245.14 ms |
| Propagate again with cached modes | 24.77 ms |
| Export with input checks via device.to_simphony() | 3.10 ms |
| Export the solved network via network.to_simphony() | 0.085 ms |
| Evaluate that component in NumPy at one wavelength | 0.036 ms |
| Export 16 external ports from a synthetic matrix | 0.257 ms |
| Export 32 external ports from a synthetic matrix | 0.763 ms |

Exporting the already-solved network cost approximately 0.035% of a fresh solve and 0.34% of a cached propagation. These percentages cover conversion only. They exclude loading Simphony and evaluating the surrounding circuit. [Native timing data](../validation/results/simphony-native.jsonl) include ranges.

The host lacks AVX. The following measurements ran under QEMU x86-64 with one CPU and 64-bit JAX. They compare two ways to use the same simulator. They cannot predict native performance on a newer workstation. The rows time a warm `ClassicalSim.run()` with one laser and detector, forcing synchronization. FD computation and circuit construction are excluded. No whole-circuit JIT is used in this table.

| Periods | Explicit instances | Compact, FG trial | Explicit FG | Compact, KLU trial | Explicit KLU |
|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 9.89 ms | 49.62 ms | 9.02 ms | 153.57 ms |
| 5 | 19 | 9.51 ms | 345.26 ms | 10.51 ms | 445.11 ms |
| 20 | 79 | 9.20 ms | 2714.53 ms | 9.03 ms | 1547.43 ms |

The compact model bypasses both internal SAX backends. Its two columns are separate measurements. At 20 periods, constructing the expanded netlist cost an additional median 540 ms for [FG](../validation/results/simphony-fg.jsonl) and 2002 ms for [KLU](../validation/results/simphony-klu.jsonl) under emulation. The maximum absolute complex S discrepancy across all three devices and both backends was below 6 × 10⁻¹⁴. The benchmark compares identical numerical sections and does not repeat field reconstruction.

### Compiling the whole circuit

For many evaluations, wrap either callable with `jax.jit` and pass a JAX wavelength array. Keep the compiled callable alive. The following example compiles the explicitly connected circuit.

```python
import jax
import jax.numpy as jnp
from simphony.classical import ClassicalSim

model = device.to_simphony(sections=True, backend="klu")
sim = ClassicalSim(ckt=jax.jit(model), wl=jnp.asarray([wl]))
sim.add_laser("left0")
sim.add_detector("right0")
print(sim.run().detectors["right0"].power)
```

| 20 periods under QEMU | First detector read | Median of next 15 | Range |
|---|---:|---:|---:|
| Compiled compact | 3.77 s | 10.19 ms | 8.88–12.59 ms |
| Compiled explicit KLU | 25.24 s | 13.98 ms | 12.37–18.06 ms |

[Compiling the entire fixed circuit](../validation/results/simphony-jit.jsonl) reduced the warm explicit penalty to about 37% in this environment. The compiled function takes wavelength as a dynamic argument, with fixed component data. The first read includes tracing and compilation in an already running Python/JAX session. A new topology or array shape may need another compilation. These timings cover the simulated detector read. They exclude imports, circuit construction and solving the electromagnetic modes. Neither this ratio nor the emulated times are forecasts for native hardware.

## Reproduce

Run on a machine with AVX and the optional environment above. Use the same environment variables from the install section.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python -m pytest -o addopts= -q tests/test_simphony.py
python validation/simphony_bench.py --prepare /tmp/eme-cell.npz
python validation/simphony_bench.py /tmp/eme-cell.npz --backend fg
python validation/simphony_bench.py /tmp/eme-cell.npz --backend klu
python validation/simphony_jit.py /tmp/eme-cell.npz
```

The first benchmark builds real EME sections at 1.55 µm and saves the same complex matrices for both backends. The replay script measures seven warm detector reads per case and three circuit builds. Its `array_assembly` field times the existing EMEPy array cascade on the same input data without Simphony detector work. On the local non-AVX host, preparation ran natively. Circuit and JIT measurements used an interactive, preloaded Python interpreter under `qemu-x86_64-static -cpu max` with one CPU selected using taskset. The absolute first-call timings will depend on which JAX operations have already compiled in that process.

## Validation

The optional integration was exercised from an installed Python 3.11 wheel under QEMU. All six tests in [test_simphony.py](../tests/test_simphony.py) passed, covering asymmetric entries, snapshots, sample interpolation, two simultaneous coherent lasers, unequal mode counts, circuit composition, detector power and JIT. KLUJAX emitted a deprecation warning about JAX's Primitive API. The Python 3.12 optional dependency set was resolved without running that integration. Both Python 3.11 and 3.12 clean CPU wheels passed 112 tests each, with three optional Simphony and four layout cases deselected per CPU run. No hosted CI was run.
