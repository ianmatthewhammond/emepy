# EMEPy CPU solver

This solver handles reciprocal, isotropic, lossless waveguides with propagating modes on a common grid. Light that the retained modes cannot carry has to be approximated. Check `missing_light` after each solve before relying on a result.

## A minimal device

```python
from emepy import EME, Layer, MSEMpy, ModelTools

wl = 1.55
layers = [Layer(MSEMpy(wl, w, .22, mesh=80), 1, wl, .159) for w in (.46, .54)]
device = EME(layers, num_periods=3)
network = device.propagate()
print(ModelTools.compute(network, {"left0": 1})["right0"])
print(device.s_parameters()[0])
print(device.missing_light, device.method_difference, device.flux_gain, device.propagation_gain)
for d in device.diagnostics:
    print(d["singular"], d["unmatched"], d["e_residual"], d["h_residual"])
monitor = device.add_monitor("yz", components=["Hy"], grid_z=[0., .1, .3])
device.propagate(left_coeffs=[], right_coeffs=[1])
y, z, field = monitor.get_array("Hy")
```

All positions, lengths and vacuum wavelengths use micrometers. With time dependence exp(−iωt), a forward wave acquires exp(+iβL). The first and last section faces are the reference planes. A periodic stack has one physical return join between adjacent cells and none after the last. The S array is ordered [frequency, outgoing, incoming] with the left modes followed by the right modes. Indices are zero based. One call handles one wavelength. A scalar frequency argument is accepted for compatibility only. Multiple values raise an exception.

## Sweeps

`emepy.sweeps.sweep` varies one of `lengths`, `periods` or `mode_counts` and reuses solved modes. Pass one row per point and one entry per layer, such as `sweep(device, lengths=[[a, b], ...])`.

For wavelength sweeps pass a function that builds a fresh device at each wavelength to `emepy.sweeps.wavelength_sweep(factory, wavelengths)`. It keeps port modes in the same order and phase from point to point, and stops when two modes are too close to tell apart. Recreate monitors after a geometry or grid change.

## What is normalized

The arrays index x first and y second. EMpy's H is on nodes. E is interpolated from cell centers to nodes with constant continuation at the outer half cells. The common quadrature uses trapezoidal weights in each direction. The edge treatment is approximate for box modes. Rectangular index profiles use area fractions to mix refractive index, then square it to obtain permittivity. Supply a new provider when changing geometry or dispersive material. Updating a stored scalar width after construction does not regenerate an index map.

Let E denote the matrix of transverse electric traces, H the matrix of (Hy, −Hx) traces, and absorb square roots of quadrature weights into both. `a.inner_product(b)` evaluates the directed quantity H_b† E_a. It is conjugate linear in b. It can be complex and need not be Hermitian. The signed integrated power of a superposition c is c† G c, with G = (E†H + H†E)/2. This is the unhalved flux integral in solver units. Absolute SI watts require physical field and area conversion and the phasor averaging factor ½. Unit forward flux makes squared amplitude a power fraction for an orthonormal propagating basis. A reactive field cannot be normalized this way.

Normalization preserves the supplied complex phase. For FD modes, activation first makes the largest transverse magnetic sample real and positive. When comparing symmetric or nearly degenerate modes, match phases and whole subspaces. Backward waves share transverse E and longitudinal H with the forward basis and reverse transverse H and longitudinal E. This sign rule assumes longitudinal reflection symmetry of the material.

## Junction model

A few guided modes cannot match the fields on both sides of a step. The solver has two passive ways to treat the remainder.

- `method="dual"`, the default, keeps that light in the retained modes. It averages two lossless projected scattering operators in flux coordinates. Each is 2P−I for an orthogonal projector onto a graph of a directional overlap, so the average never creates power, but it can lose some. It tends to overestimate transmission at abrupt steps.
- `method="admittance"` absorbs that light at each junction. It tends to underestimate transmission, and the loss builds up over many junctions.

Both are passive for the idealized modes that the solver fits to the sampled fields. The sampled fields themselves can still show gain with many modes on a coarse grid. `flux_gain` measures that, and a warning is raised above 1.001.

### How far to trust a result

`missing_light` estimates, for light entering in each port, the power fraction that leaves the retained modes. At every junction it takes the part of the field that the next modes cannot reproduce. It adds these parts as fields along the device, each with the phase of light at grazing angle in the cladding. They add up in a steep section and cancel in a gradual one. A second sum over plane waves in every direction catches gratings that radiate at an angle. The larger of the two counts. A warning is raised above `tolerance`, 0.01 by default.

`method_difference` is the largest difference in port power between the two methods. **It is not a convergence test.** Thinner slices make each junction weaker, so the two methods approach each other even when both are wrong:

| 0.5 to 1.0 µm taper | True loss | Error of `dual` | `missing_light` |
|---|---:|---:|---:|
| 0.02 µm long, 64 slices | 0.105 | 0.104 | 0.145 |
| 0.5 µm long, 100 slices | 0.040 | 0.040 | 0.135 |
| 2 µm long, 40 slices | 0.002 | 0.002 | 0.044 |
| 10 µm long, 80 slices | 0.000 | 0.000 | 0.004 |

For gratings, 0.22 µm thick with one mode, compared with the full-vector solver:

| Widths, period and count | True loss | `missing_light` |
|---|---:|---:|
| 0.49 and 0.51 µm, 0.5 µm, 100 periods | 0.06 | 0.064 |
| 0.49 and 0.51 µm, 0.5 µm, 300 periods | 0.17 | 0.196 |
| 0.46 and 0.54 µm, 0.5 µm, 20 periods | 0.19 | 0.185 |
| 0.46 and 0.54 µm, 0.5 µm, 60 periods | 0.47 | 0.453 |
| 0.46 and 0.54 µm, 0.6 µm, 20 periods | 0.10 | 0.190 |

`missing_light` is an estimate and not a bound. It ignores reflections, usually overstates the error of tapers and steps, was tuned on such gratings and can be off by a factor of three there, and does not see errors in the effective index, which shift the stop band of a grating. For a firm answer raise `num_modes` until powers settle, or use a full-vector solver.

Transmission of the fundamental mode at 1.55 µm for a 0.22 µm thick strip with indices 3.48 and 1.44, one retained mode:

| Device | Two full-vector solvers | `dual` | `admittance` |
|---|---:|---:|---:|
| Step from 0.5 to 1.0 µm | 0.893, 0.897 | 0.997 | 0.834 |
| 0.46, 0.54, 0.46 µm with a 0.159 µm middle | 0.996, 0.997 | 1.000 | 0.947 |
| 2 µm taper, 0.5 to 1.0 µm, 10 slices | 0.998, 0.998 | 1.000 | 0.953 |
| Ten-period grating, 0.46 and 0.54 µm | 0.995, 0.989 | 0.955 | 0.559 |

`dual` is the better default for gradual devices. `admittance` was closer for the large step here and for the rib in issue 12.

### Absorbing closure

At each port form G₀ by retaining the blocks of G with equal β. This makes propagation unitary in G₀. With D = E†H, use the least-norm adjustment H₀ = H + E(E†E)⁻¹(G₀−D), giving E†H₀ = G₀. No edit is applied to singular values of the returned S.

For each half-space let P be the projector onto its electric trace span and use

```text
Y = H₀ G₀⁻¹ H₀† + y (I − P)
(Y_L + Y_R) U = 2 [H₀L H₀R] a
b = blockdiag(G₀L, G₀R)⁻¹ [H₀L H₀R]† U − a
```

Here a and b are the incident and outgoing vectors, U the common electric trace, and y the ratio of Frobenius norms of H and E after whitening both requested bases in G₀.  Extra buffer modes are excluded from this estimate. The solver reduces these equations to the column span of the traces and solves all input columns together. Each side satisfies Y E = H₀. Substituting the second equation in the third shows that incoming power minus outgoing power in G₀ is y times the sum of squared norms of (I−P)U on each side. The load is a physical approximation. It omits coherent return from the discarded channels. Repeated discontinuities can accumulate excessive loss even if a single interface looks plausible.

The remaining choices are for comparison only.

- `balanced` solves the outgoing-wave sum and difference equations. It can gain power and violate reciprocity. Use it for comparison.
- `projection` and `least_squares` are diagnostic methods. The former can reproduce extreme artificial gain. The latter fits both tangential equations in a scaled field norm. The low-level `emepy.scattering.junction` accepts `projection_rcond` and `admittance` for sensitivity checks.

## Validation and limitations

Inspect both `flux_gain` and `propagation_gain`. They give the largest generalized eigenvalue of S†GS relative to G, using the original grid metric and the propagation-compatible metric, respectively. A measured gain above one is a numerical warning even when the model metric is passive. In a reciprocal complex basis check C S against (C S)ᵀ, with C the block-diagonal unconjugated EᵀH pairing. The per-junction diagnostics include the raw and fitted reciprocity errors, H adjustment, overlap singular values and relative E and H continuity residuals per excitation. A large residual indicates a poor trace match. It does not measure radiated power.

Set `mode_buffer=k` to include k additional propagating modes per section. The public S keeps the requested prefix at each end. Extra external inputs are zero and their outgoing channels are omitted. Inspect `full_network` for those channels. `require_partner=True` checks weakly represented requested families using a minimum cluster overlap of 0.1. This is a diagnostic heuristic. Without a buffer a missing degenerate partner outside the computed set cannot be detected. A cut through a known near-degenerate port cluster raises. The old spurious-mode heuristic is available explicitly as `ModelTools.purge_spurious`. Automatic deletion would renumber the ports.

The cache is local to one EME, with eight entries by default. Keys include the node and cell-center samples of permittivity, grid, wavelength, count, boundary, solver version, PML flag and tolerance. Unrecognized providers bypass reuse. `reset(False)` keeps the geometry and cache. `reset()` clears both. Supply deterministic permittivity functions. MPI distributes mode solves when requested and reconstructs fields locally on each rank. MPI scaling has not been tested.

Monitors accept xy, xz, yz or xyz, component subsets, per-period mesh counts and selected z positions. At an internal boundary a cut uses the downstream limit. Forward sources launch in the downstream basis and reverse sources in the upstream basis. At the outer boundaries launch inward. Custom sources belong only to their associated monitors. With no explicit end input a custom source replaces the default unit left drive for that monitor. Public S is always the source-free two-sided response. A source does not create an extra network pin. A monitor request triggers a reverse reflection sweep and forward pass per distinct excitation. Without monitors the field pass is skipped.

The returned model supplies named pins, `s_parameters()` and `ModelTools.compute`. EMEPy no longer builds on Simphony, so its circuit, duplicator and subcircuit classes are gone. Wrap the dense S array to use it in a circuit library. Loss, gain, PML, anisotropy, evanescent channels, vendor solvers and end-to-end adjoints remain outside this validation.
