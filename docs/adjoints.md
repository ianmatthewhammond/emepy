# Shape derivatives and close interfaces

Select a numerical model before you optimize. Always compare a gradient against finite differences of the same objective and repeat the experiment on a finer discretization.

| API | Forward model | Derivative | Limits |
|---|---|---|---|
| `Planar.value_and_grad(epsilon, lengths)` | Scalar 2D TE expansion with stretched transverse boundaries | Per-pixel adjoint, fixed leads | Isolated guided ports and real scalar permittivity |
| `eme.network_gradient()` | Existing EME layers, modes and junctions | Reverse the star products, including feedback, hidden modes and repeated cells | Layer lengths and component scattering matrices. Holding cross sections fixed |
| `Optimization.optimize(design)` | Existing EME, with its selected junction | Centered differences, two solves per coordinate, plus the center | Diagnostic and compatibility path. Depends on the grid, mode selection and difference step |
| `Taper.value_and_grad(strip, design)` | Complete finite spectral expansion of a centered rectangular dielectric strip | Multimode reciprocal adjoint plus exact geometry derivatives | Fixed leads, one mirror symmetry sector, lossless dielectrics, PEC transverse box |
| `mode_derivative(strip, width, indices)` | Same transverse eigensolver | Analytic propagation-constant and modal-subspace derivatives | An isolated propagating mode or cluster with a gap to its complement |

## A six-coordinate example

All distances use micrometers. Input and output widths are full widths. Interior coordinates alternate half-width and longitudinal position. Changing x by 1 nm changes the full width by 2 nm. Increasing a z coordinate moves that vertex down the guide.

```python
import numpy as np
from emepy import Strip, Taper

model = Strip(order=(10, 8), box=(2.0, 1.6), wavelength=1.55, height=.22)
shape = Taper(left=.50, right=.76, length=2., slices=8)
x = np.array([.285, .5, .360, 1., .330, 1.5])
value, gradient = shape.value_and_grad(model, x)
history = shape.maximize(model, x, steps=5, step=.010)
print(value, gradient, history[-1])

def power(point):
    widths, lengths, _ = shape.sample(point)
    return model.solve(widths, lengths).transmission

d = np.array([0., 0., 1., 0., 0., 0.])
h = 1e-5
print(gradient @ d, (power(x + h*d) - power(x - h*d))/(2*h))
```

The initial geometry is a deliberately nonmonotone taper. Each section has the exact mean width of its portion of the piecewise linear polygon. The Jacobian integrates the two linear basis functions and their derivatives with respect to the endpoint positions. Boundary contributions cancel because the width is continuous. If a vertex lies on a slice boundary the second derivative can jump. Check several difference steps. `Taper.from_region(region)` reads the endpoints, length and slice count of a symmetric DynamicRect2D. Supply the material indices, wavelength, thickness and spectral truncation separately to Strip. The original raster and the mean-width representation can share the same area per slice while differing within a slice.

The ascent method uses the norm of a step in the coordinates above and halves a trial step until a sufficient increase occurs. It does not apply process rules. Recheck the final design with a larger box, higher order and more slices. Verify it independently before use.

## What the spectral solver matches

With the time convention exp(−iωt), choose exp(+iβz) and H = (Hy, −Hx). In the transverse expansion, E′ = i P H and H′ = i Q E. P and Q are real symmetric. We solve PQ E = β² E and H = QE/β. The real basis functions satisfy PEC walls. Ex is even in x and y, Ey is odd in both, Ez is odd in x and even in y. This sector contains the usual lowest quasi-TE mode. It cannot describe asymmetric or polarization-converting devices.

The material operator uses the inverse rule normal to each wall, the direct rule for tangential components and the inverse of the projected permittivity for eliminating Ez. Indicator integrals and their moving-wall derivatives are analytic. The constitutive matrices of an order (nx, ny) model have dimension (2 nx − 1) ny. Dense eigenproblems and interface solves scale cubically in this dimension. Keep BLAS thread counts modest on small cases.

A junction enforces both trace continuities in a shared basis. The finite PEC problem has guided modes, traveling box modes approximating radiation and evanescent channels. They all connect across the next interface. Propagation uses outgoing branches from the launch planes to avoid growing exponentials. Only the traveling channels at the two exterior leads appear in `solution.s`. The box walls can return radiation. The number and spacing of box modes depend on box size. Compare both box size and order, especially close to cutoff. There is no automatic mapping from an arbitrary set of MSEMpy modes to this complete basis.

For unit incident flux in a single channel, `transmission` and `reflection` report fundamental-channel powers. The sum can fall below one. Other open channels carry the balance. Unitarity and reciprocity test the lossless finite problem. They alone cannot certify the open-device answer. Evanescent amplitudes can exceed one. EMEPy never clamps them to enforce a power limit.

## Derivatives and degeneracies

For a given layer, let u be the solution launched from source i and v the solution launched backwards from detector j in the same reciprocal system. Integrating the derivative of the reciprocity flux gives

```text
δ S_ji = (i/2) ∫ [ E_vᵀ δQ E_u − H_vᵀ δP H_u ] dz
δ |S_ji|² = 2 Re[ conj(S_ji) δ S_ji ]
```

These equations use bilinear reciprocity inside the integral and conjugation in the real objective. The matrix products include all mode pairs and all internal reflections. Pair integrals use expm1 and the analytic coincident-root limit. A width derivative changes the operators. A length derivative inserts the uniform layer generator. The fixed-lead derivative needs no perturbed eigensolves. In a repeated interior subspace the scattering derivative is invariant under a rotation of that subspace. The power of one selected exterior port does depend on which basis was chosen at a degenerate lead.

```python
from emepy.providers import mode_derivative
from emepy.spectral import sensitivity

g = sensitivity(model, [.46, .54, .46], [.159])
print(g.value, g.widths, g.lengths)
d = mode_derivative(model, .54, indices=(0,))
print(d.beta, d.reduced, d.tangent.shape)
```

For a simple root, d.reduced[0,0] is dβ/dw. The stacked E and H derivatives in d.tangent use parallel transport. At a repeated root include the entire cluster. The eigenvalues of d.reduced are first-order splittings. Use d.dprojector for basis-independent changes, including the coupling to backward and reactive modes. The phase of an individual eigenvector at an exact degeneracy is arbitrary.

`OperatorModel(evaluate, derivative)` accepts a pair of callables returning (P,Q) and (dP/dw,dQ/dw). This allows a differentiable fitted operator on a common basis. Both pairs must be real symmetric with consistent sizes. The caller is responsible for physical calibration and the domain of validity. The original learned fundamental-mode weights do not supply these matrices.

## Existing devices and the old optimizer

For an existing EME object, `g = eme.network_gradient(source=0, target=None)` differentiates the squared magnitude of a single scattering coefficient. The default target is the first right port. The ports are numbered from zero with the left ports first. The derivative is independent of monitor drives. Each entry of g.lengths varies all copies of that layer together. For a real perturbation to a local parameter, contract each component change as `np.real(np.sum(g.parts[k] * delta_s))` and include g.return_join for a periodic return. The conjugation is already in the seed. Forward and transposed star products give the two local incident maps. Repeated blocks accumulate both contributions to the same array, preserving logarithmic scaling with the period count.

The historical backward-monitor product returned wrong signs and depended on the sampling density. Calling compute_final_gradient now raises an explanatory error. The older optimize method preserves its three outputs, uses the actual port objective and returns centered finite differences of that objective. The output monitor fits the forward and backward traces of every retained mode simultaneously. The port coefficients remain authoritative. The analytical strip adjoint is opt-in. Do not interchange gradients of the two numerical models.

## Planar index maps

Use `Planar` for scalar 2D TE experiments with arbitrary transverse profiles. The electric field points out of the device plane. The API takes **relative permittivity**. Square the real refractive index first. Each row describes one transverse section sampled on model.x. The solver adds homogeneous cladding and complex-stretched cells on both sides. Only the first and last rows serve as external leads. Lengths and gradient rows correspond to the interior sections.

```python
from emepy import Planar
import numpy as np

model = Planar(n=40, extent=1., wavelength=1.55)
x = model.x
lead = np.where(abs(x) < .13, 3.4757**2, model.clad**2)
middle = model.clad**2 + 9 * np.exp(-(x/.18)**4)
epsilon = np.stack([lead, middle, lead])
power, d_power_d_epsilon = model.value_and_grad(epsilon, [.4])
print(power, d_power_d_epsilon.shape)
```

For a geometry derivative, multiply this array by the derivative of the sampled permittivity with respect to the chosen coordinate and sum. The calculation uses a complex symmetric transverse finite difference operator, the unconjugated reciprocity pairing and the diagonal of the integrated forward and detector fields. The derivative of the optical power is real. Use a smooth material map for a shape gradient. An abrupt binary threshold produces zero slope for most subpixel motions.

The default sample spacing is extent/n. Both endpoints are reserved for cladding and the physical grid has 2n−1 points. In the fixed leads this experimental implementation selects traveling modes with real β above the cladding light line and absolute imaginary β below 0.001 per µm. Check that the selected modes remain confined and stable under increased extent, finer spacing and a change of padding. Inspect `solution.layers[0].count` and `solution.layers[-1].count` before interpreting port indices. Avoid nearly degenerate lead modes, cutoff, or changing the chosen channel between solves. With complex stretching the exterior absorption and normalization of weakly confined modes require independent convergence checks. The vector strip solver uses a different boundary condition and a different polarization model.
