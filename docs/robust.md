# A robust TE mode converter with a reasoning agent

The experiment asks for high TE₀ → TE₁ power from a 300 nm guide into a 580 nm guide through a 600 nm design region. The core and cladding indices are constant at 3.47 and 1.4440224359379057. This is scalar planar TE with open transverse boundaries. See the [interval solver](intervals.md) for conventions and derivatives.

## The agent boundary

An external agent proposes the physical section count, rail connectivity and initial geometry. A Mask has one flat list of lower and upper transverse endpoints per axial section. All coordinates are in µm. Lengths must sum to 0.6. One local optimization holds the contact graph fixed. A new proposal can change that graph. The external agent sees trial measurements and may issue a new proposal with a different split, stub or taper.

The package does not call any model service. The accompanying experiment used live reasoning-agent decisions between fits. The example below replays its selected starting topology through the bounded optimizer. In a new study, put the new proposal in the same JSON format, run the trial command and inspect its training samples before deciding what to do next.

```python
from emepy import Mask, Mesh
from emepy.robust import optimize, snap_nm, evaluate, summarize

start = Mask(
    rows=[[-.2645,-.0398,.0899,.19], [-.343,-.065,.117,.217],
          [-.364,-.0775,.0771,.1772], [-.342,-.0617],
          [-.2746,.1875], [-.2855,-.056], [-.2723,-.0327]],
    lengths=[.085,.08,.082,.109,.08,.082,.082],
)
result = optimize(start, mesh=Mesh(14), steps=32)
candidate = snap_nm(Mask(**result["mask"]))
print(summarize(evaluate(candidate, Mesh(32,cells=8))))
```

Use the archived proposal JSON for exact replay. Serial Python execution is the default. For parallel execution pass a ProcessPoolExecutor as pool under a main guard. Keep numerical library thread counts at one per process.

## Experiment protocol

The nine training cases are the Cartesian product of 1500, 1550, 1600 nm and full-width biases of −20, 0, +20 nm. A positive bias moves each lower edge outward by half the bias and each upper edge outward by half. Both leads change too. Section lengths stay fixed under bias. The input and output modal bases are recomputed for every case. The 25-point validation grid adds wavelengths 1525 and 1575 nm and biases −10 and +10 nm. The 16 new cases are a holdout only if the designer has not used them for selection.

The optimizer maximizes an auxiliary lower bound on all nine conversions plus 0.02 times the mean conversion. Linear constraints preserve axial lengths ≥80 nm, nominal transverse widths and gaps ≥100 nm, and a connected core including the leads. The contact graph retains a strong spanning path with at least 40 nm overlap at the narrow process limit. Non-contacting pairs on successive slices retain at least 10 nm transverse separation. This local geometric screen is insufficient for foundry rules. The optimizer retains the best measured feasible minimum over all probes. Record the termination status and inspect refinement separately. A small step can converge to a local optimum.

Use nanometers in wavelength and bias tuples passed to evaluate. Supply the physical nominal mask without bias. The analytical reverse pass covers the walls and all lengths. A fixed common width shift leaves those derivatives unchanged in the chain rule. Each scenario produces T into TE₁, T0 into TE₀, fundamental reflection R, a gradient and checks for gain, reciprocity and port counts. A nominal-only control uses only 1550 nm and zero bias. Its starting topology may already encode earlier broadband learning. Use it to measure the effect of changing the local objective.

## Replay from the checkout

After installing the package, use fresh output directories.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python validation/robust_search.py start.json fit --elements 14 --check 24 --steps 32
python validation/robust_replay.py fit/mask.json ranked --snap --elements 24 32
python validation/robust_replay.py ranked/mask.json blind --elements 24 36 --extend --holdout
```

Freeze the geometry before the third command. The extended run keeps the fine transverse step and absorber step while increasing the physical and absorbing widths. Compare the 25-point minimum and matched individual cases. These do not bound the continuous band.

For independent pulses in the optional Meep environment use the following command. This CLI takes bias in µm. Each shot saves all five wavelengths and the exact drawing.

```sh
python validation/robust_meep.py ranked/mask.json --res 40 80 --output readings.jsonl
```

Check direct material sampling, native Yee-grid modal projection, source purity and shifts of the grid origin. Touching rectangles can produce a numerical seam with Meep subpixel averaging on some grids. A finer sampling density alone does not certify the geometry. The accompanying experiment includes a separate area-averaged material control. A 2D scalar validation does not establish fabricated or 3D performance.
