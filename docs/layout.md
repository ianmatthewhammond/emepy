# Two-port layouts and reference checks

Install the `layout` extra and activate a gdsfactory 9 PDK. Use micrometres throughout.
The adapter reads polygon points and port centers in physical units. A GDS file must
retain its optical ports, for example via `write_gds(..., with_metadata=True)`.

```python
import gdsfactory as gf
from emepy.layout import from_component, named_s

gf.gpdk.get_generic_pdk().activate()
component = gf.components.taper(length=2, width1=0.5, width2=1)
strip = from_component(
    component, gf.pdk.get_layer_stack(), cells=2,
    indices={"si": 3.48, "sio2": 1.44}, vertical_walls=True,
)
S, ports = strip.solve(wavelength=1.55, mesh=40, span=3, num_modes=1)
print(strip.sections, ports, S)
print(abs(named_s(S, ports)["o1@0", "o2@0"])**2)
```

Use `strip.layers(...)` to inspect or manually assemble the same EMEPy layers.
The solver returns outgoing rows and incoming columns. SAX 0.18 accepts the
dense pair `(S, ports)` directly. Its dictionary uses (input, output) keys.
The sample mesh and slices here are small integration checks. Refine both
for design work and verify convergence of the modal basis.

The supported shape is one straight or symmetric linear taper on a single
core layer. Optical port names default to o1 at the left and o2 at the
right. Supply `ports=(left_name, right_name)` for other names. The two
ports must face west and east. The polygon must agree with their widths,
centers and reference planes. Layout X propagates along solver z. Layout Y
maps to solver x. The stack height maps to solver y. The transverse window
is centered on the strip, with height midpoint `zmin + thickness/2`.
The adapter uses the core level's output layer and assumes its polygons
are already resolved. It rejects extra patterned layers. The box and clad
provide material names for a homogeneous infinite background. The user
supplies positive real refractive indices at the solve wavelength. The
generic PDK has inclined sidewalls. Setting `vertical_walls=True` explicitly
approximates these by a rectangle. Taper slices use midpoint widths and
zero-length endpoint mode bases. A straight uses one uniform section.

## Reproducing the numerical comparisons

Run in a new scratch directory beside the EMEPy checkout and the supplied
`emepy-plan` directory. The lock records the Linux CPython 3.11 dependencies.
The two reference projects come from the pinned archives. Keep their
environment separate from regular EMEPy installs.

```bash
set -e
refs=../emepy-plan/references
v=../emepy/validation
(cd "$refs" && sha256sum -c SHA256SUMS)
tar xf "$refs"/meow-*.tar.gz
tar xf "$refs"/gplugins-*.tar.gz
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r "$v/meow_requirements.txt" ./meow './gplugins[meow]'
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest meow/src/tests/{test_results_match,test_eme_fixes}.py
python -m pytest gplugins/gplugins/meow/test_meow_simulation.py
export PYTHONPATH=../emepy
python -m pytest -m layout -s ../emepy/tests/test_layout.py
for d in evanescent_coupler mmi taper; do
    python "$v/meow_export.py" meow "$d"
done
python "$v/meow_compare.py" meow evanescent_coupler.npz mmi.npz taper.npz
python "$v/layout_compare.py"
python "$v/layout_sax.py" --prepare
python "$v/layout_sax.py"
```

The local Xeon E5520 lacks AVX. The pinned MEOW tests failed during
collection when jaxlib 0.9.2 checked CPU support. For this host, continue
after installation and environment setup with the following commands.

```bash
export PYTHONPATH=../emepy
python -m pytest -m layout -s ../emepy/tests/test_layout.py
for d in evanescent_coupler mmi taper; do
    python "$v/meow_portable.py" meow "$d"
done
python "$v/meow_compare.py" meow evanescent_coupler.npz mmi.npz taper.npz
python "$v/layout_compare.py" --portable
```

The portable path makes a disposable source copy, omits SAX imports, and
uses NumPy for the JAX array and exponential calls. It assembles every
connection as one sparse system with SciPy. This exercises MEOW's original
geometry, local Tidy3D mode provider and interface formulas. The upstream SAX/KLU device sweeps and gplugins' full S-parameter wrapper
remain unverified. No cloud solver ran. Under QEMU, all five unmodified
MEOW tests in `src/tests/test_eme_fixes.py` and EMEPy's two-mode SAX test
[passed](../validation/results/qemu-regressions.txt) in 182.35 seconds.
Run this from the separate layout environment with the original MEOW tree.

```bash
PYTHONPATH=../emepy:meow/src JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu \
qemu-x86_64-static -cpu max .venv/bin/python -m pytest -c ../emepy/pytest.ini \
    -o addopts= -p no:cacheprovider meow/src/tests/test_eme_fixes.py \
    ../emepy/tests/test_layout.py::test_sax -q
```

The exports store numeric fields, transverse grids, indices, directed overlaps,
interface matrices and cascades. The replay uses the original order and
`exp(+2πi n_eff L/λ)`. MEOW uses half the unconjugated transverse bilinear
integral, a plain transpose and a 0.001 relative singular-value cutoff.
Raw MEOW disables reciprocity and passivity corrections. Defaults apply
reciprocity and the upstream singular-value inversion. The EMEPy projection
comparison keeps self terms and conjugation, with a different cutoff. Its
default admittance solve also models unresolved channels. The JSON reports
both directions and all four blocks versus raw MEOW. For the raw and default
cascade checks, both systems reuse identical interface matrices. EMEPy's
other cascade errors compare the different formulations to raw MEOW.
Power follows upstream row zero, including taper columns 1, 3 and 5.
The supplied Tidy3D CSVs establish power only.

## Local CPU results

The GDS write/read tests passed for a 2 µm straight and a 2 µm taper with
two midpoint sections. Maximum absolute complex differences against manual
layers were 4.27 × 10⁻¹⁴ and 6.79 × 10⁻¹⁵, respectively. The rejection
test covers reversed labels, a bend, unacknowledged inclined sidewalls and
a factor-of-1000 polygon mismatch. Both devices were converted to named
pairs and back. The native two-mode SAX test skipped because jaxlib
requires AVX. The separate [SAX round trip](../validation/layout_sax.txt)
ran SAX 0.18.2 under QEMU with the two single-mode layout results at
60 samples per axis. Both the straight and taper returned a maximum
complex difference of zero. The dictionary keys also matched SAX exactly.
After running the portable setup, reproduce the library conversion with
`python "$v/layout_sax.py" --prepare` followed by
`qemu-x86_64-static -cpu max .venv/bin/python "$v/layout_sax.py"`.
This emulates only the conversion step.

For the C2 sweep, each entry below is the largest absolute discrepancy in
power from the matching stored Tidy3D CSV. The last column gives the length
for the EMEPy admittance result. Click each device name for its plot.

| Device | Samples | Output mode | MEOW raw | MEOW defaults | EMEPy admittance | Length (µm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Coupler](../validation/meow_evanescent_coupler.png) | 100 | 0 | 0.001271 | 0.001216 | 0.004306 | 23.2323 |
| [MMI](../validation/meow_mmi.png) | 100 | 0 | 0.006410 | 0.006070 | 0.007980 | 59.3939 |
| [Taper](../validation/meow_taper.png) | 45 | 0 | 0.009390 | 0.007598 | **0.062983** | 2.7273 |
| Taper | 45 | 2 | 0.003285 | 0.003886 | 0.006561 | 0 |
| Taper | 45 | 4 | 6.13 × 10⁻¹⁸ | 4.76 × 10⁻¹⁶ | 6.12 × 10⁻¹⁸ | 1.5909 |

The default C2 gate **fails** on taper mode 0. Reusing identical MEOW
interfaces in EMEPy yielded a maximum complex cascade difference below
10⁻¹³ across all three devices. This isolates the discrepancy to the
interface formulation for these shared modes. The comparison does not
establish convergence of the mode provider.

At the taper step from zero-based cell 24 to 25 the smallest singular
value of the summed overlaps is approximately 3 × 10⁻⁹, while the other
four are near 2. The projection method retains that weak direction at
its standard 10⁻¹⁰ relative cutoff. EMEPy refused 30 ill-conditioned
cascades out of 45 and the remaining subset showed a maximum absolute
complex error over 1,640. The plot identifies these points as partial.
Matching MEOW's preset 0.001 cutoff for the EMEPy projection method
restores all 45 lengths. The largest power error becomes 0.009390 at
1.8182 µm. The complex cascade difference against raw MEOW is still
1.47 × 10⁻⁶. The first five-mode basis has a maximum self-overlap
departure from identity of 1.76 × 10⁻⁴. The remaining difference is
consistent with different self terms and conjugation.

Two additional raw interface methods were checked on the same arrays.
Use `junction(left_modes, right_modes, method="dual")` from
`emepy.scattering` as an optional comparison for the taper. It passed
the power target in this sweep but failed the independent issue 12
check. Keep the interface method explicit when reporting a result.

| Maximum absolute power error | Coupler | MMI | Taper 0 | Taper 2 | Taper 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| dual | 0.000230 | 0.002181 | 0.003999 | 0.003651 | 6.13 × 10⁻¹⁸ |
| balanced | 0.001270 | 0.006057 | 0.007444 | 0.003862 | 6.13 × 10⁻¹⁸ |

## Separating provider and adapter discrepancies

The [60-node run](../validation/layout_results.json) and [120-node run](../validation/layout_fine.json)
compare a 0.5 µm straight and a 0.5 to 1 µm taper, both 2 µm long and
0.22 µm thick, at 1.55 µm. Both use a 3 µm square window and generic
PDK indices. The cladding polygon explicitly covers the window in
gplugins. The taper has two midpoint slices and exact port sections.
The portable run uses gplugins for layout extrusion, sectioning and
mode calculation, followed by default MEOW interfaces and the independent
sparse solve. Repeat the finer run with
`python "$v/layout_compare.py" --portable --mesh 120`.

| Nodes per axis | Straight n_eff EMEPy | Straight n_eff MEOW | Taper power EMEPy | Taper power MEOW |
| ---: | ---: | ---: | ---: | ---: |
| 60 | 2.353151 | 2.463126 | 0.901410 | 0.945563 |
| 120 | 2.429865 | 2.445899 | 0.884904 | 0.953985 |

The comparison uses one fundamental mode. The report keeps the complex
matrices in each solver's original basis. EMEPy fields are resampled onto
the MEOW cell centers after moving the core center to the origin. MEOW
fields are interpolated to Hz locations. The real flux entries use the
unhalved integral for both providers in EMEPy, MEOW order. The original
MEOW normalization includes ½, which gives approximately twice the
unhalved integral after resampling. For field shape comparisons E and H
are normalized separately to remove impedance units. The E overlap sets
one common phase for both residuals. Minimum taper E overlap improves
from 0.955 to 0.987 with mesh refinement. Taper power still differs by
0.069 at 120 samples. Mesh refinement alone has not established device
agreement, and the mode basis and slice count remain small.
