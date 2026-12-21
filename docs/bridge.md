# One optical graph, three physical models

Odette brought a drawing from the Factory to the Fold. She wanted to know whether the device Tim tested in the lab would still be the device on the page. Her test was to change what counts as a mode, then check the complex amplitudes and the gradients at the other end.

This example is in [validation/bridge.py](../validation/bridge.py). Run it from the repository root with a CPU environment and the current checkout on PYTHONPATH. It writes one JSON record per check. The graph and operation registry are separate. Only the graph is serialized.

```python
from emepy.graph import Graph
from emepy.vector import Vector
from validation.bridge import Grating, layer_graph, provider

recipe = layer_graph().to_json()
graph = Graph.from_json(recipe)

strip = Vector(order=(9, 8), box=(1.6, 1.4))
a = graph.run(ops=provider(strip), left=.46, width=.54, right=.46, length=.159)

grating = Grating(harmonics=7)
b = graph.run(ops=provider(grating), left=1.25, width=.5, right=1.25, length=.26)
print(a["power"], b["power"])
```

The inputs are distances in micrometers. Each run first computes the three modal bases. It uses the same middle basis for the first interface, propagation and second interface. Two Redheffer products connect the sections, then the exterior ports select traveling channels. The example attaches an explicit transverse compatibility marker. A test rejects a join between gratings with different periods even when they have the same matrix size. A transverse grid change requires an explicit transfer operation and a test of what it preserves.

| Model bound to section | Meaning of width | Boundary | Default power |
|---|---|---|---|
| Strip | Width of a centered dielectric strip | Conducting transverse box | Fundamental transmission |
| Vector | Width of a centered dielectric strip in this example | Stretched exterior, terminated by conducting walls | First guided mode transmission |
| Grating | Slit width, one period for a cladding lead | Transverse periodicity | Specular transmission |

The checks for Strip, Vector at two orders and Grating compare every complex external entry against a separate load-elimination cascade. The local maximum error was below 5 × 10⁻¹⁶. A direct centered perturbation of each graph agreed with the reciprocal adjoint in width and length to below 2 × 10⁻⁹ per µm. These are checks of the implementation. At orders (7,6) and (9,8), Vector gave 99.489% and 99.618% transmission, but its interior width derivatives were −0.0912 and −0.0700 per µm. A model can require much finer resolution for derivatives than for transmission.

## RCWA as a new section operation

For normal-incidence scalar TE in one periodically patterned dimension, the transverse basis is the real orthonormal Fourier series with constant, cosine and sine terms. Project the periodic dielectric directly onto these functions. In the EME convention the operators are P = kI and Q = kε − diag(kx²)/k. The Fourier coefficients of a rectangular slit come from its exact integral. Differentiating the two moving walls gives the width derivative. The [RCWA mathematical reference](https://rcwa.readthedocs.io/en/latest/mathematics.html) describes the common Fourier and scattering structure.

Degenerate traveling lead pairs are explicitly aligned to cosine and sine. For signed outgoing amplitudes combine each pair as (c ∓ i s)/√2. The three exposed orders are −1, 0, +1 on each side for this fixture. A translated slit gives a predictable phase shift, so the tests detect index and sign errors that power alone would miss. The specular channel omits power sent into side orders.

At 1.55 µm the example has a 1.25 µm period, 0.5 µm cladding-filled slit, 0.26 µm film thickness, core index 2.10 and lead index 1.45. The 65-column Fourier solution gave 86.2177% specular transmission. Its independent periodic finite-difference control uses a discrete Helmholtz stencil, exact cell fractions and outgoing discrete plane-wave leads. The errors below include the phase of all six outgoing coefficients for normal incidence.

| Interior cells across × along | Direct specular power | Maximum complex amplitude discrepancy |
|---|---:|---:|
| 32 × 8 | 0.861768 | 0.00446 |
| 64 × 16 | 0.861987 | 0.00112 |
| 128 × 32 | 0.862143 | 0.000279 |

The limit of a uniform film is checked against Fresnel reflection and transmission. Oblique incidence, TM, doubly periodic patterns, loss and vectorial polarization mixing remain outside this demonstration. Those cases require their own electromagnetic operators and port definitions.

## A different graph for time stepping

A [Yee lattice](https://meep.readthedocs.io/en/latest/Yee_Lattice/) carries electric and magnetic fields at staggered spatial and temporal locations. One step advances H from E, then E from the new H. The graph uses a fixed-count loop with a typed state. The scattering star product would be inappropriate here. The periodic vacuum check advances 1,024 steps and compares both fields to the exact discrete traveling wave, including its half-time shift. The local maximum field error was below 5 × 10⁻¹⁴.

[validation/bridge_yee.py](../validation/bridge_yee.py) is an optional specialization of that exact loop shape. It checks the serialized topology before representing the step with JAX scan. The dynamic parameter ε changes the effective Courant number C = C₀/√ε. Magnetic fields are impedance normalized. For Fourier step angle θ, the angular increment per time step obeys sin(ω/2) = C sin(θ/2). The example differentiates the observation cos(θj − ωN) including the material dependence of the initial traveling wave. A vmap batches four permittivities, and jit compiles the batched value and gradient. Use a supported JAX environment with 64-bit enabled. This check says nothing about GPU speed or inverse design on arbitrary FDTD geometries.

## What the learner missed

A nearly uniform high-index film is an adversarial test for a scalar transmission interpolant. Four equally spaced thicknesses at integer optical half waves are all resonant. In the observed run the local residual was 1.03 × 10⁻¹². The interpolator predicted essentially unit transmission at 2.5 half waves, where the actual value was 0.50623. The next audit caught the discrepancy at 2.49 half waves. Subsequent queries in that context required exact simulation.

The second run limited the span of four training points to λ/(4 ncore). The midpoint needed a fresh solve and returned 0.50623. This heuristic cannot certify a narrower resonance. Include material, basis, geometry, wavelength, discretization, boundary conditions, units and operation revision in the identity of stored data. For final designs, request exact evaluation and then independently increase the fidelity. Interpolation is suitable for proposing candidates. Use the physical model for acceptance and derivative checks.

## Reproduce

```bash
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python validation/bridge.py
python -m pytest -q tests/test_bridge.py
JAX_ENABLE_X64=1 python validation/bridge_yee.py
```

## Local checks

The JAX example ran under x86 CPU emulation with 64-bit arithmetic on four relative permittivities (1, 1.5, 2.25 and 3). After 257 steps, the largest absolute discrepancy in the sampled field was 1.4 × 10⁻¹⁴. The largest discrepancy in its derivative with respect to permittivity was 5.5 × 10⁻¹³. These are comparisons against the discrete dispersion relation at the same discretization. Testing hardware acceleration requires a separate run on the intended device.
