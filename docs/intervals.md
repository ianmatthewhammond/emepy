# Asymmetric planar TE mode conversion

`IntervalTE` models an ordered stack of planar, longitudinally uniform sections between two centered dielectric slab leads. Each section can contain one or more disjoint dielectric intervals. The solver uses the **full transverse domain** to permit conversion from an even TE0 input to an odd TE1 output. An even-only reduction would force this conversion to zero.

## Baseline

```python
from emepy.intervals import IntervalTE, Experiment, Mesh

rows = (
    (-.30, -.10, .00, .10),
    (-.40, -.10, .00, .10),
    (-.30, .10),
    (-.30, .00),
)
lengths = (.15, .15, .15, .15)
spec = Experiment(wavelength=1.55, left=.30, right=.58)
model = IntervalTE(spec, Mesh(12))
r = model.evaluate(rows, lengths)
print(r["T"], r["T0"], r["R"], r["ports"])
print(r["gradient"][:12], r["gradient"][12:])
```

All coordinates and distances are in µm. The first row contains two high-index regions spanning −300 to −100 nm and 0 to 100 nm. Within a row every pair is ordered left to right. The coordinates must increase strictly and remain inside the unstretched transverse domain. Empty rows represent homogeneous cladding. Nonnegative lengths describe the distance along propagation. The two leads lie outside those lengths. The baseline length is 600 nm.

At this mesh the nominal result is approximately 0.608156 TE1 transmission, 0.140291 TE0 transmission and 0.013230 TE0 reflection. There are two input-side guided modes and three output-side guided modes. Additional channels can carry power. Summing those three reported fractions does not give an energy balance.

## Reading the result

- `T` is the squared magnitude of the entry in column 0 and row `ports[0] + 1` of the external S matrix. `T0` and `R` are the corresponding first output and first reflected mode powers.
- `ports` gives the two exterior guided-mode counts. The input and output fundamental modes must be even and the second output mode must be odd. Physical nodal fields are reconstructed before checking parity. For the stated width range, the computed propagation constants also agree with the analytic slab dispersion relation under mesh refinement.
- `gain` is the largest singular value of the **whole guided S matrix**, squared. `reciprocity` is the largest absolute entry of S − Sᵀ. No amplitudes are clipped. Inspect both and refine whenever results are sensitive to the grid or the selected guided modes.
- `gradient` contains derivatives of T per µm in the exact order of flattened row coordinates, followed by derivatives with respect to every individual section length. There is no derivative for lead dimensions. If the total length is fixed, a change to one section length needs a compensating change elsewhere. Subtract the two length derivatives for such an exchange.
- `model.solve(rows, lengths)` returns the complete guided S matrix in `.s` and the internal modal amplitudes in `.waves`. Public solution arrays are independent of the row cache.

For the example above, check the directional derivative of exchanging 1 µm of length from the second section to the first with a small finite difference.

```python
import numpy as np

d = np.array([1., -1., 0., 0.])
h = 1.e-6
def value(z):
    sol = model.solve(rows, z)
    return abs(sol.s[r["ports"][0]+1, 0])**2

print(r["gradient"][-4:] @ d)
print((value(lengths + h*d) - value(lengths - h*d)) / (2*h))
```

## Material geometry and derivatives

The transverse model is `ElementTE` with cubic finite elements and a complex coordinate extension. Exact quadrature of products of cubic interpolants integrates each subinterval of silicon, including intervals wholly inside one element. In physical coordinates let φ(x) be the local cubic interpolation vector, whitened by the same mass factor as the eigenproblem. A right endpoint contributes the permittivity contrast times φ(x)φ(x)ᵀ to the material derivative. A left endpoint contributes its negative. This varies the dielectric at the actual wall and preserves the first derivative at a shared element edge. Second derivatives can vary across element boundaries.

For each join the scalar modal matrices obey H = E diag(β/k). Solving C = Eₗ⁻¹Eᵣ once gives D = Hₗ⁻¹Hᵣ by diagonal scaling. Incident amplitudes on the right satisfy d = Lc + δ, where c leaves the junction on the right. Simultaneous continuity reduces to

```text
[C + D + (C − D)L] c = 2a + (D − C)δ
```

Here a is left incidence. The solver eliminates successive right-hand loads and reconstructs internal launches in the reverse traversal. It retains all finite transverse channels internally, including decaying and radiation modes. The electric basis change uses an actual linear solve because a scalar reciprocal basis may still contain poorly resolved, nearly repeated nonguided roots.

The objective derivatives use the forward and reciprocal detector solutions. Closed-form integrals of modal pairs give the field overlap at each wall, including counterpropagating terms. Section-length derivatives evaluate the position-independent generator contraction on the left face. Neither derivative requires solving perturbed eigenproblems. The design must keep its interval topology during a differentiation. Connectivity and minimum-feature constraints are handled by the separate design layer.

## Bias and validation limits

A full-width bias of +20 nm means moving each left wall by −10 nm and each right wall by +10 nm. Increase **both** fixed lead widths by 20 nm as well. Supply the already-biased input to `IntervalTE`. The solver applies no bias automatically. Keep the axial lengths unchanged for this process model.

The baseline T values at 12, 20 and 40 physical elements were approximately 0.608156, 0.606844 and 0.606836 using 4, 5 and 10 stretched cells per side. The order sequence is not monotone. The 40-element output TE1 effective index differed from the infinite-slab analytic value by about 0.000041. A separate linear axial finite-element solve at 10 transverse elements and 64 axial subelements per section differed by about 0.000134 at worst across all complex S entries. It uses the same transverse discretization and lead conditions. Independent full-wave comparisons and checks of padding and window size remain essential for design acceptance. These planar results do not model a fabricated three-dimensional slab of finite thickness.
