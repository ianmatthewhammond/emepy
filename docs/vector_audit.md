# Which power is the interface reporting?

For closely spaced rectangular steps, compare the existing sampled-mode solver with a second calculation using a shared complete transverse basis. The following example preserves the input and output planes. All lengths use micrometers.

```python
from emepy import EME, Layer, MSEMpy
from emepy.vector import Vector

sections = [(.46, 0.), (.54, .159), (.46, 0.)]
device = EME([
    Layer(MSEMpy(1.55, w, .22, mesh=64), 1, 1.55, length)
    for w, length in sections
], quiet=True)
legacy = device.s_parameters()[0]
model = Vector(order=(12, 11), box=(1.6, 1.4), padding=.5, stretch=1.)
solution = device.vector_solve(model)
print(abs(legacy[1, 0])**2, solution.transmission, solution.reflection)
print(model.power_report(solution))
```

The new adapter reads nominal built-in MSEMpy rectangles and checks their indices, dimensions, centers and cell samples. Set `symmetry=False` for offsets. It requires a single finite stack, matching wavelength and cladding, ordinary FD boundaries and uncropped rectangles. It rejects external mode providers and custom index functions. Use `PixelSection` directly for sampled permittivity maps. For multiple periods of two alternating widths use `Vector.periodic`.

Each finite layer, including the original first and last lengths, stays inside the reference planes. Semi-infinite leads reproduce those end materials. The coherent solve uses the supplied Vector window, symmetry sector, stretch and order. The output includes all guided lead channels selected by that solver. It does not transfer the legacy finite grid, requested mode counts, monitor sources or cached fields. Inspect the physical mode identities before comparing indices across solvers. The original EME network stays available.

For a vanishing gap the legacy result retained 95.4341% summed outgoing power with one mode per side. The independent sum of the discarded-load powers was 4.5659%. Four modes per side left the missing-power effect almost unchanged. The full-vector calculation retained unit transmission at zero length and approached it continuously. At 159 nm the legacy fundamental transmission was 95.3771% and Vector gave 99.6620% at order (12,11). A separate 50 pixels/µm Meep calculation gave 99.6714%. Reflection still differed materially, 0.00682% versus 0.05373%. Refine both models before interpreting the small reflection.

## A meter for the projected load

The legacy admittance junction approximates the missing subspaces with independent local loads. Its new diagnostics expose both loads at each join. For a complex incident vector `a` containing both sides' local drives, use the following calculation.

```python
import numpy as np
d = device.diagnostics[0]
a = np.array([1., 0.])
left, right = [np.vdot(a, load @ a).real for load in d["load_gram"]]
print(left, right, d["load_balance_error"])
```

The example uses isolated left incidence. In a cascade the drive at each join also includes internal reflections. Each load is the squared norm of the common electric trace projected onto one unresolved subspace, times the reference admittance. Their sum agrees with G₀ − S† G₀ S in the propagation-compatible metric. The diagnosis is about power removed by this closure. It cannot say where real radiation goes or how much returns at the next discontinuity.

A raw H/E norm ratio depends on the choice of coordinates within a degenerate modal group. The new load uses inverse power weighting. For each side compute tr(G₀⁻¹ H† H) and tr(G₀⁻¹ E† E), then take the square root of the ratio of sums. Buffer channels stay outside this estimate. In orthonormal coordinates this reduces to the original norm ratio. The regression checks invariance under complex changes of basis with unequal column norms and with nonorthogonal unit-flux columns.

## Coherent gain and aperture diagnostics

For the measured traces M = E† H and G = (M + M†)/2, the largest generalized eigenvalue of S† G S relative to G is the coherent outgoing ratio. The physical net outward power also includes interference between incident and outgoing waves. For unit input power the worst net outward fraction is the largest generalized eigenvalue of the Hermitian part of (S+I)† M (S−I) relative to G. In the ideal orthogonal limit this equals the outgoing ratio minus one. Finite sampling and complex stretching can break that relation.

`Vector.solve` and `Vector.periodic` now check both guided coefficient and aperture criteria. The latter also accepts `return_report=True` to return the pair (S, diagnostics). A coarse full-vector test gave coefficient gain 0.998084 and aperture gain 1.015440 for the same join. Both routes warn. `strict=True` rejects the calculation. These are guided fields in a finite aperture excluding the stretched layers. Missing radiation and evanescent fields make a positive residual a refinement signal. No singular values or scattering entries are altered.

## Matching and numerical conditioning

The reduced spectral matcher avoids a large factorization on well-conditioned problems. When a separate E or H elimination becomes singular or amplifies intermediate traces excessively, the solver falls back to simultaneous continuity of both tangential fields. It balances both equation blocks and column magnitudes, then restores the original coordinates. This resolves a case where a reduced inverse gave about 0.000508 absolute error despite a well-conditioned physical matching system.

Spectral interfaces check trace-space tags when both providers supply them. Direct use of custom untagged matrices puts responsibility for the common frame on the caller. Pure evanescent interior sections are supported. Both exterior leads must supply at least one traveling port. An immediately reversed pair reuses the same interface with swapped coordinates. The tests cover exact barrier tunneling, mismatched basis frames and wavelengths, repeated modal changes of coordinates and explicit versus periodic strict checks.

## Unresolved ports

A singular physical flux metric prevents a power interpretation even when strict mode is disabled. Both modes reject that case. For a resolved metric, non-strict mode warns on excessive aperture gain and returns the raw matrix. Strict mode rejects it.
