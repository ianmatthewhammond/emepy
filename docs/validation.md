# Local CPU validation · 21 December 2026

The branch fixes the demonstrated phase and periodic assembly errors. It also reproduces the two supplied Lumerical transmission magnitudes within 0.0002. **The default junction loses too much power in the tested grating and taper.** It should remain experimental. The strongest next test is a converged numerical reference for one discontinuity and a pair of identical discontinuities with a variable separation. Compare complex reflection, through power and radiation before extending the model to longer stacks.

The code under test was `d11d956` on `local/validated-eme`, based on `b22bd7e`. Later additions contain validation data, scripts and documentation. All measurements were local. No remote simulations or hosted CI ran. See [solver conventions](numerics.md), [reference setup](layout.md) and [installation instructions](install.md).

![Saved rib results, continuity residuals and grating refinement](../validation/results/checks.png)

## Acceptance ledger

| Gate | Outcome | Evidence |
|---|---|---|
| A1, A2 | Pass | [Junction tests](../tests/test_junction.py) and [topology tests](../tests/test_topology.py) cover matched and mismatched impedances, zero length, split sections, 38 phase cases on a 5 × 7 grid, rotations, permutations and nonorthogonal coordinates. Absolute tolerance 10⁻¹⁰ for analytic S. |
| A3 | Pass in scope | Signed backward flux and complex conjugation checked. Reactive normalization, mismatched grids, dependent modes and unsupported PML fail explicitly. No evanescent or lossy propagation claim. |
| A4 | Pass for finite differences | Analytic checks, exception restoration and a [device width derivative](../validation/results/derivative.json) agree. Relative error in complex S₂₁ derivative was 4.53 × 10⁻⁹. Legacy end-to-end adjoint optimization remains unverified. |
| B1 | Pass | Simultaneous global equations agree with sequential and doubled assembly through 50 periods, including unequal terminal counts. A deliberate missing return join failed at P = 2. No field invocation on S-only solves. |
| B2 | Pass for buffered incident ports | Stock maxima reproduced. A [39-point buffer study](../validation/results/buffer.jsonl) covers all eight requested counts. At total count 16 each passes the partner check. |
| B3 | Pass for the specified four-mode test, open for general use | No S edits. Measured worst coherent power ratios were 0.982983 at the junction and 0.982984 including propagation on the saved four-mode inputs. Some high-order external bases exceed tolerance. |
| B4 | Pass for magnitudes | Updated rib errors 0.000193 and 0.000144. Relative phase and reflection lack verified common reference planes. |
| B5 | Open | Both public scripts reconstructed. Transmission changes with mesh parity in #33. The ladder shows no net gain for the tested input. Missing channels and convergence remain unresolved. |
| C1 | Fail | [Grating sweep](../validation/results/grating.csv) passes assembly and the last two domain and mode refinements. The uniform mesh test and independent device comparison fail. |
| C2 | Fail for default | All 245 lengths evaluated. Coupler and MMI meet the 0.01 threshold. The default taper error is 0.062983. Two alternatives pass these power sweeps but have other failures. |
| C3 | Pass on fixtures | [Field tests](../tests/test_fields.py) use an independent global connection solve with interior sources in first, middle and last periods, both end excitations, boundary injections, rectangular grids, subsets and standing waves. Port and field flux agree on the analytic uniform guide. |
| D1 | Pass locally | Fresh wheels on CPython 3.11.18 and 3.12.3 each passed 109 CPU tests, including the 17 original cases or stronger replacements. Three optional native layout tests passed. The fourth passed under QEMU alongside five upstream MEOW regressions. Wheel tests took 83.38 and 84.45 s. |
| D2 | Pass for tested geometry | Straight and taper manual versus GDS complex discrepancies < 4.3 × 10⁻¹⁴. Single-mode named SAX conversions round-trip exactly. The gplugins device comparison differs. See [layout validation](layout.md). |

## The rib result and the limits of passivity

For [issue #12](https://github.com/BYUCamachoLab/emepy/issues/12), the original slab is 0.1 µm thick. The two-mode comparison uses the follow-up structure with a 0.2 µm slab. Both use 1 µm wavelength. Do not mix the reference matrices. Saved original fields isolate the junction from changes to sampling and the FD backend.

| Retained per side | Original max absolute S | New max absolute S on the same fields |
|---:|---:|---:|
| 3 | 191.183 | 0.988020 |
| 4 | 1.01359 | 0.988020 |
| 6 | 769.490 | 0.988020 |
| 12 | 56.516 | 0.988024 |

The original code inverted overlaps along poorly matched directions. For three retained modes the third left mode needs the fourth right mode. Even four modes gave excess first-input power of 1.02433 at the join and 1.04926 after the unintended extra interface. The new first-input power is 0.97619 on those same four modes. The 60° rephasing test now gives zero reflection and unit transmitted power. It previously produced reflected and transmitted powers of 3 and 4.

The [fixed 24-mode replay](../validation/results/buffer.jsonl) with partner checks enabled rejects the unbuffered 3, 5, 6 and 12 prefixes. For four external modes, adding internal channels from 4 to 16 reduces the first-input E and H mismatch from about 15.3% and 15.6% to 5.55% and 6.14%. Changes in the fundamental transmission magnitude from 16 to 20 to 24 internal modes are under 0.000001 per step. The residuals remain nonzero. Exposing **all** 24 original modes as external ports gives measured coherent device gain 1.02557 despite model gain below one. That basis is outside tolerance. The model enforces orthogonality of distinct propagation constants. The sampled fields can violate it. Preserve both metrics.

On the updated rib the modern FD result is 0.988031 and 0.986022 versus Lumerical EME 0.988224 and 0.986166. The separate hybrid FDE/EMEPy matrix gives 0.987973 and 0.986868. [Raw diagnostics](../validation/results/ribs.jsonl) include continuity, rank, singular values, overlap matching, the H adjustment and power. The optional historical singular-value inversion is saved as a comparison only. The solver never uses that edit.

## Other reports

[Issue #33](https://github.com/BYUCamachoLab/emepy/issues/33) uses a 3 / 12 / 15 µm right / double / right guide. The second incident mode remains predominantly TM at all three grid sizes, with TE fraction below 0.056. The script samples a hard edge on a grid. A one-node change can alter the sampled dimensions and the supermode beat phase. The results support a discretization concern. They do not isolate a unique cause.

| Grid | Right-going integrated output | Left-going output | Maximum measured gain | Model gain |
|---:|---:|---:|---:|---:|
| 200 | 0.561732 | 0.009160 | 1.001136 | 0.999264 |
| 201 | 0.606585 | 0.007461 | 1.000546 | 0.999397 |
| 401 | 0.590592 | 0.007818 | 0.999673 | 0.999451 |

[Issue #35](https://github.com/BYUCamachoLab/emepy/issues/35) launches from the right. On the 200-node, ten-mode ladder, transmitted left and reflected right powers were 0.18633 and 0.000268. Worst measured coherent gain was 0.99517. Large local electric intensity can accompany confinement or interference. Missing flux cannot be classified as physical radiation without convergence evidence. [Reconstructed ports](../validation/results/ports.jsonl) and [401-node rerun](../validation/results/parity401.jsonl) use the published geometries without plotting the full 3D arrays or applying the scripts' singular-value edits.

## Grating and independent comparisons

The 50-period test uses 0.46 and 0.54 µm widths, 0.22 µm thickness and 0.159 µm per section. All 41 wavelengths include the original 21-point grid. Across all 80 rows including refinement samples, complex S agreed with independently connected sequential arrays to 1.06 × 10⁻¹⁴. The maximum absolute change in the last two refinement steps was 0.03046 for the mesh, 0.00000052 for domain size and 0.003881 for basis size. The threshold was 0.005.

At 1.55 µm on a uniform 96-node grid, default transmission was 0.04225. One join has model power gain about 0.98289. Terminating omitted modes independently at each of 99 joins compounds loss. With the same EMEPy fields the dual method gives 0.81188. The [portable MEOW run](../validation/results/grating-meow.jsonl) at 96 nodes gives 0.62721. The FD effective indices differ by about 0.032. With [silicon-aligned grids](../validation/results/aligned.jsonl) at 10, 5 and 3.33 nm core spacing, dual transmission approaches 0.59386, 0.62373 and 0.63218 respectively. Default transmission stays below 0.005. At 1.60 µm the finest dual result still differs from MEOW by 0.1714. None of these is a validated golden grating result.

The [MEOW fixture replay](layout.md) used the pinned mode and interface implementation with a separate sparse connection solve because native JAX requires AVX. Matching the interface blocks exactly gives complex cascade differences below 10⁻¹³. The power errors below use the same mode arrays and each formulation's own joins.

| Maximum absolute power error | Coupler, 100 lengths | MMI, 100 lengths | Taper, 45 lengths × 3 outputs |
|---|---:|---:|---:|
| Admittance, default | 0.004306 | 0.007980 | 0.062983 |
| Dual | 0.000230 | 0.002181 | 0.003999 |
| Balanced | 0.001270 | 0.006057 | 0.007444 |

Dual overestimates transmission on the supplied two-mode rib, giving about 0.9999 for both channels. Balanced can produce gain, including transmitted power above 1 on a grating. The default does well on the isolated rib but is too dissipative on closely spaced steps. These are separate physical approximations. Automatic selection by geometry is unsupported.

## Performance

[Single-thread CPU timings](../validation/results/timings.jsonl) use five samples after warmup. The 20-period, 48-node example took 0.282 s cold including construction, range 0.261–0.291 s. Reusing modes took 0.028 s. A requested 400-position Hy cut took 0.034 s. A [fresh stock replay](../validation/results/legacy20.txt) took 43.16 s after construction, including 40.59 s in unrequested field work. The earlier audit measured 47.1 s total. Stock peak RSS in the fresh run was 119 MiB, compared with 134 MiB through the candidate device benchmarks including field and warmup calls. These are process peaks for different workloads. The device results changed because the assembly, sampling and numerical methods changed. The timing comparison does not establish equivalence.

The equivalent eight-mode projected solve took 0.140 s in a scalar loop and 0.0101 s vectorized, a 13.9× speedup with maximum complex discrepancy 2.0 × 10⁻¹⁵. The distinct admittance solve took 0.0420 s. The 128-edge rectangle took 0.248 ms. Binary doubling used 18 star products at 1,000 periods. Peak RSS through the benchmark was 155 MiB. Individual 401-node studies used about 1.76 GiB.

## Reproduction

From the checkout use `bash validation/run.sh` for the two clean wheels or add `--numerical` to run the longer CPU studies. With the installed Python environment, run the following for additional checks.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -m pytest -m fast
python -m pytest -m integration
python -m pytest -m reference
python validation/mutate.py
python validation/derivative.py
python validation/benchmark.py
python validation/grating_methods.py
python validation/aligned.py
python validation/reports.py 33,401,10
python validation/summary.py
```

The mutation command intentionally produces a failing test and exits successfully only if the defect is caught. The summary command verifies the stored arrays and reports individual reference failures. See [layout setup](layout.md) for the isolated MEOW environment. With the portable tree on PYTHONPATH, run `validation/grating_meow.py` for the independent grating comparison.

### Reproduce the issue #12 study

From the local workspace, keep the reference matrices outside the repository.
The original material reconstruction used complex dtype even when samples
were real. The modern reconstruction passes real samples. The stock archives
contain complex fields, nodes, indices, retained masks, incident vectors and
phase information before and after filtering. The output NPZ files include
raw, cascaded and diagnostic edited matrices. Reserve about 500 MB.

```bash
mkdir -p .results/stock .results/rib
git archive b22bd7e | tar -x -C .results/stock
uv venv --python 3.11 .results/legacy
uv pip install --python .results/legacy/bin/python -r requirements-legacy-3.11.txt
PYTHONPATH="$PWD/.results/stock" .results/legacy/bin/python validation/capture_stock.py .results/fields
python validation/ribs.py .results/fields .results/rib ../emepy-plan/references
python validation/buffer.py .results/fields
```

### Review disposition

Neon identified phase mixing, the projection instability, reversed interpolation
weights and double application of masks. Its dual and balanced formulations are
available for sensitivity checks. Opus reviewed each stage separately. The first
review identified the ignored center and double sampling of rectangle profiles.
The second motivated a propagation-compatible metric, separate measured and fitted
reciprocity diagnostics, and explicit cluster and cache safeguards. The third
caught an S-only call overwriting a monitor's previous excitation. Cache aliasing
and backward-source direction were also flagged as potential issues. Inspection
showed that ActivatedLayer already copies modes and Source already normalizes
direction. Tests now cover both cases. These were code reviews. Numerical
measurements and public-API tests were run independently on this host.
