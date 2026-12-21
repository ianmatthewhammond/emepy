# Full-vector EME with open transverse boundaries

`emepy.vector.Vector` is an experimental CPU solver for nonmagnetic, lossless, isotropic dielectric structures. All lengths are in µm. Use it to check radiation, abrupt steps, offset rectangular cores and sampled permittivity maps. Compare several orders, physical windows, padding widths and stretch values before interpreting results. The fastest convergence check is the propagation constant of the input guide.

See the [interface audit](vector_audit.md) for the EME adapter and consistent explicit and periodic aperture checks.

## A narrow guide, a wider section and a narrow guide

```python
import numpy as np
from emepy.vector import Vector, Rectangle, PixelSection

model = Vector(order=(10, 9), box=(1.6, 1.4), padding=.5, stretch=1.)
sections = [.46, .54, .46]
lengths = [.159]
solution = model.solve(sections, lengths)
report = model.power_report(solution)
print(solution.transmission, solution.reflection)
print(report['ex_fraction'], report['aperture_gain'], report['worst_net_outward'])

seed = np.zeros_like(solution.s)
row = solution.layers[0].count
seed[row, 0] = 2 * solution.s[row, 0].conjugate()
dw, dl = model.vjp(sections, lengths, seed)
print(dw, dl)
```

The exterior sections are semi-infinite. The only finite section in this example is 159 nm long. `vjp` differentiates real(sum(seed * S)). A seed of twice the conjugated transmission amplitude therefore differentiates the squared magnitude. Widths are full widths. Only *interior* sections vary, so no derivative of a changing lead projection is implied. The same model works with `Taper.value_and_grad` for a symmetric piecewise linear taper.

This small example gives approximately 0.99639 fundamental transmission. At order (12,11) the result is approximately 0.99662. Reflection changes much more in relative terms, from 0.00000683 to 0.0000682. A high transmission alone does not establish convergence.

## Off-center sections and polarization

```python
m = Vector(order=(7, 6), box=(1.6, 1.4), padding=.3, symmetry=False)
core = Rectangle(width=.42, height=.21, x=.061, y=-.039)
sections = [.46, core, .54]
sol = m.solve(sections, [.15])
info = m.power_report(sol)
print(info['ex_fraction'], info['gram'])
seed = np.zeros_like(sol.s)
j = sol.layers[0].count
seed[j, 0] = 2 * sol.s[j, 0].conjugate()
wall, length = m.geometry_vjp(
    sections, [.15], seed, [(0, 0, 'width'), (0, 0, 'x'), (0, 0, 'y')]
)
```

A tuple of disjoint rectangles defines a multi-core section. An optional index on each rectangle overrides the default silicon index. Empty tuples give homogeneous cladding in the interior. A coordinate triple picks the zero-based interior section and rectangle followed by width, height, x or y. When an independent change would reorder coincident boundaries in the inverse material projection, the derivative is rejected. Avoid differentiating through a change of topology.

With `symmetry=True`, the solver retains the sector in which Ex is even in x and y. Use `symmetry=False` for tilted polarizations, offset or multiple cores and sampled maps. The full model takes the maximum sine harmonic number on each axis. The symmetric model takes the number of selected harmonics per axis. For example, symmetric order (5,4) corresponds to even m up to 8 and odd n up to 7 in the full (8,7) model. A centered device has identical complex S in this sector in both representations to the tolerance of the regression test. Degenerate guided modes have no unique polarization ordering. Check their fields or the whole cluster before comparing individual indices.

The returned S uses the reciprocal bilinear normalization EᵀH = 1 for guided modes, where H denotes (Hy, −Hx). `solution.transmission` is the squared magnitude of S from the first left port to the first right port. `power_report` independently integrates conjugated flux on the physical rectangle excluding the stretched region. It returns the following diagnostics.

- `ex_fraction` is integrated |Ex|² divided by integrated |Ex|² + |Ey|². It describes the transverse polarization, excluding Ez.
- `gram` is the Hermitian power metric of the guided modes. `channel_power` rescales each single-port squared magnitude by its output/input diagonal flux ratio. `outgoing_fraction` includes cross terms in the guided superposition.
- `coefficient_gain` is the maximum squared singular value. `aperture_gain` uses the generalized eigenproblem for S† G S against G.
- `net_outward_fraction` includes forward/backward interference of the guided traces. `worst_net_outward` maximizes it over coherent inputs. The aperture excludes the stretched region, radiation and evanescent contributions. These diagnostics cannot certify the power balance of the entire electromagnetic field.

The full centered 159 nm example at (7,6), padding .3, has Ex fractions of 0.982 and 0.017 in each lead. The test checks that cross-polarized transmission vanishes by symmetry. At full order (9,8), the same geometry yielded coefficient gain 1.00102. The solver warns when this quantity exceeds 1 + gain_tol (default 1.001) or an individual coefficient magnitude exceeds 1 + 1e−8. Set `strict=True` to raise an arithmetic error. For explicit stacks strict mode also checks the physical aperture gain and worst net outward flux. The periodic shortcut checks coefficients only. No amplitudes are clipped.

## Sampled cross sections

```python
m = Vector(order=(5, 4), box=(1.6, 1.4), padding=.3, symmetry=False)
x = [-.24, -.09, 0., .24]
y = [-.17, -.10, .11]
epsilon = np.array([[3., 4.], [9., 10.], [6., 5.]])
stack = [.46, PixelSection(x, y, epsilon), .54]
s = m.solve(stack, [.18])
seed = np.zeros_like(s.s)
j = s.layers[0].count
seed[j, 0] = 2 * s.s[j, 0].conjugate()
gradients, dl = m.pixel_vjp(stack, [.18], seed)
print(gradients[0].shape)  # (3, 2)
```

The coordinates are cell edges. Supply positive real relative permittivity n² on cells indexed by x, y. Outside the supplied grid the region is filled with homogeneous cladding. Each interior layer can have its own nonuniform grid. The reverse pass contracts the derivative of each projected material matrix with the integrated forward and detector solutions. It computes the derivatives for all pixels without a perturbed eigenproblem for each parameter. Grid edges are fixed. For a moving hard wall use the rectangle derivative or a separately validated differentiable geometry sampler.

## Boundary and material discretization

The fields vary as exp(+iβz − iωt). A rectangular PEC box terminates a quadratic complex coordinate stretch on each side. The stretch is one in the physical box and 1 + i s u² in the padding, with u running from zero to one and s equal to `stretch`. The transformed relative permittivity and permeability have diagonal multipliers (sy/sx, sx/sy, sx sy). Setting both padding and stretch to zero recovers the closed PEC benchmark.

The transverse expansion uses cosine-sine for Ex, sine-cosine for Ey and sine-sine for Ez. The longitudinal Hz basis uses cosine-cosine. The solver integrates interfaces analytically and the smooth stretch by Gauss quadrature. Tangential Ez uses projected permittivity before inversion. For the normal components, it projects reciprocal permittivity in the normal direction for each slab, inverts that matrix, then projects along the tangent. This handles stepped index jumps without smoothing their positions. Piecewise box and pixel representations of identical sections are tested against each other.

The resulting operators satisfy E′ = i P H and H′ = i Q E. The generalized medium makes P,Q complex symmetric. The outgoing branch of each nonguided mode decays along its propagation direction. Guided modes use positive real β and may retain a small signed imaginary residual from the finite representation. The selector uses Re(n_eff) above the cladding index and |Im(n_eff)| below `guided_tol` (default 0.01). Check this criterion under refinement, especially near cutoff or a weakly confined mode. A mistaken branch assignment, finite basis or parasitic growth can invalidate a result. Ports are limited to guided modes while *all* channels connect internally. A dense eigensolve and dense interface solves cost cubic work in the transverse basis dimension.

## Fast checks and long gratings

```python
m = Vector(order=(10, 9))
beta = m.guided_betas(.46, count=1)
print(beta * m.wavelength / (2*np.pi))
raw = m.periodic(.46, .54, .159, .159, count=50)
```

`guided_betas` uses ARPACK shift-invert near a specified effective index, defaulting just above the maximum material index. It checks residuals of the requested modes. A 465-dimensional lead test on the development CPU took about 0.44 s for one propagation constant compared with 1.74 s for the complete basis, with absolute β disagreement below 3 × 10⁻¹⁴ per µm. This was one timing sample and small cases can be slower. The shift-invert stage retains a dense LU factorization. The partial spectrum is useful for phase checks only.

`periodic` computes two complete spectra, a dressed interface and a reversed join, then applies binary doubling. It returns only the external S matrix, with reference planes at the first entrance and final exit. The test compares against an explicit stack. For 50 periods at 1.55 µm and fixed (1.6,1.4) physical window, padding .5 and stretch 1, T moved from 0.9071 to 0.7804 to 0.7010 at orders (12,11), (16,15) and (18,17). At order (6,5) an under-resolved mode gave T above 1.10, caught by the gain check. Changing stretch alone from 0.5 to 2 at order (16,15) changed T by only 0.00051. With the narrower (1.28,1.0) window, .32 padding and stretch 1.35, order (20,16) gave T = 0.5873. There is no converged reference grating prediction here. Check guided phase, full complex scattering and the transmitted and reflected powers against higher resolution and an independent solver before drawing physical conclusions.
