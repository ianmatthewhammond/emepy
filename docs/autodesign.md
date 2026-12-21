# Agentic autodesign in EMEPy

An agent can change a physical device while another algorithm optimizes its dimensions. Keep three pieces separate so each can be tested.

| Object | Responsibility | What survives a change |
|---|---|---|
| [Blueprint](../emepy/blueprint.py) | Immutable physical layers, dimensions in µm and material coordinates | Same geometry can be read independently by EME and Meep |
| [Evaluator](../emepy/experiment.py) | Device to typed [Graph](graphs.md), solver and differentiable objective | Mesh, material model and port convention remain explicit |
| [Campaign](../emepy/autodesign.py) | Proposed edits, bounded optimization, evidence and acceptance | Completed trials in SQLite, exact JSON export and reasons for rejection |

This release supports planar scalar TE campaigns. Shape rows give full centered widths. Density rows give transverse relative-permittivity fractions from left to right across a fixed centered span, with linear interpolation between cladding and core **permittivities**. Different rows can have different axial lengths. Every candidate keeps the same total length. The separate [full-vector solver](vector.md) supports other cross sections and gradients. The automatic campaign does not silently substitute a planar calculation for a vector device.

## Start a study

From the repository after installation, use a new output directory.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python validation/autodesign.py study
python validation/specialize.py study/winner.json
```

Or use the library directly.

```python
from emepy import Blueprint, Campaign, Search

seed = Blueprint("shape", [[0.44]], [0.8])
with Campaign(seed, path="example.db", search=Search(steps=5, batch=2)) as c:
    for trial in c.run(4):
        print(trial["reason"], trial["estimates"][-1]["loss"], trial["flags"])
    best = c.best()
    if best:
        print(best["design"])
```

Repeat construction with matching parameters to reopen a ledger. Each new run adds trials until the budget is spent, including the initial seed. One coordinator owns a file. A trial is committed atomically at completion. A numerical failure consumes one trial and records its error. The stock policy skips previously attempted designs, including failures and line-search probes. Interruptions before a commit require resubmission. Change the revision string for local modifications or new custom model versions. Context mismatches refuse to mix records.

## Connect an agent

Use `ask()` to see stock proposals, or call `submit(reason, device, parent=trial_id)` directly. An action of `measure` skips optimization. An action of `binary` thresholds and tries gradient-ranked flips. Each flip is simulated. Pass `tile_rules=TileRules()` to require a connected core, lead contact, minimum tile pitch and no checkerboard contacts for binary masks. A constrained binary trial tries the first feasible repair within two flips. Use `rules.repairs` to explore other repairs. With tile rules enabled, run automatically attempts a binary finish on the best eligible relaxation if the budget permits. Override with `finalize=True` or `finalize=False`. These checks do not certify foundry compliance. For a concrete symmetry-breaking example see [the mode converter](search.md).

A Python policy receives a detached JSON-compatible state and returns pairs of reasons and blueprints. The observer sees the accepted inner iterates and may stop a branch early. The next round can change geometry, family or number of controls. Never mutate a solver while its derivative is being evaluated.

```python
def policy(state):
    last = state["trials"][-1]
    if len(last["design"]["lengths"]) == 1:
        yield "allocate two controls across the mismatch", Blueprint(
            "shape", [[0.39], [0.50]], [0.4, 0.4]
        )

def watch(device, result):
    return result.loss > 0.001

with Campaign(seed) as study:
    for trial in study.run(1, policy=policy, observe=watch):
        print(trial["accepted"])
```

An external process can instead send newline-delimited JSON to the installed library. The initial seed is measured when the ledger opens. Each line produces one JSON response. A new ledger with `--odd` targets the first odd output mode in a 600 nm device. Use `--tiles` to enforce the mask checks. Input contains data only. The process exposes no arbitrary Python operation.

```sh
OPENBLAS_NUM_THREADS=1 python -m emepy.studio live.db <<'JSON'
{"op":"ask"}
{"op":"optimize","reason":"split at the center","parent":0,"design":{"kind":"shape","rows":[[0.39],[0.5]],"lengths":[0.4,0.4]}}
{"op":"best"}
JSON
```

Other verbs include `round`, `state`, `measure`, `binary` and `inspect`. The last returns the graph recipe for a design. This local single-writer protocol is intended for trusted callers. New trial requests must satisfy the fixed footprint, bounds, section and tile limits. A custom agent can continually consume accepted results and issue new proposals. The supplied policy is deterministic and local.

## Physics and optimization

The [element solver](../emepy/element.py) solves the transverse scalar Helmholtz pencil in cubic finite elements, using analytic complex coordinate stretching outside the physical aperture. Four-point Gauss integration on each material subinterval exactly integrates the degree-six products. A Cholesky-like factorization uses a transpose for the complex symmetric mass matrix. The field product at each moving wall supplies its derivative even when the wall passes through a mesh node. This is accurate for this TE formulation. A vector normal electric-field jump needs a different treatment.

At a join, solve simultaneous continuity of electric and magnetic traces in the same transverse space, retaining the entire discrete basis including evanescent modes. Only guided modes reach the exterior. Reciprocity uses a bilinear product. Measured time-averaged flux uses a conjugated product. A coefficient norm by itself is a reliable power measure only for suitable normalized propagating ports. See [the interface audit](vector_audit.md).

Use `ev.explicit(device)` to get an unfused graph and registry. Run with `graph.run(ops, device=device)["exterior"].s` and compare to `ev.model.solve(device).s`. The specialized graph uses a single elimination sweep with interior wave reconstruction and a reciprocal reverse pass. A custom objective supplies a scalar loss and a complex array with dL = Re sum(seed * dS), plus a JSON-compatible config() method for provenance. Leads are fixed. ModeTarget selects a right-going channel by within-lead index. Check identity and phase when comparing meshes. Reported transmission and reflection fields always refer to fundamental input and output. The odd target's power is 1 minus its loss.

The inner loop can use the even sector for centered shape devices with the fundamental objective. A natural Neumann boundary at the center removes odd modes. The controller recomputes the full result and checks both loss and gradient before using the result. All independent tiles and other objectives use the full domain. A bound graph is reused by section count. Small per-model caches reuse repeated sections. No learned estimates enter this acceptance path.

## What qualifies

The default meshes use 12, 20 and 28 elements with 4, 7 and 7 exterior elements per side. The two finest meshes hold exterior discretization and stretch fixed. A separate fourth solve adds two interior and two absorbing elements on each side at unchanged pitch, testing sensitivity to domain truncation independently. Require stable port counts, largest squared singular value at most 1.00001 and reciprocity discrepancy at most 1e−8 on all grids. Compare the finest two, and separately the wider domain against the finest mesh, for absolute loss, fundamental T and R changes up to 1e−4, and absolute gradient changes up to 0.003 per coordinate. Adjust Limits for the objective and units. A small absolute tolerance can be a large relative error in reflection. Numerical criteria are empirical. An external reference, convergence study and fabrication review remain separate. `best()` excludes unconfirmed and relaxed designs by default. A study may have no eligible result.

With Meep and its Python bindings available, run the independent holdout on the default experiment.

```sh
python validation/autodesign_meep.py study/winner.json --lattice --res 40 80
python validation/autodesign_meep.py study/winner.json --lattice --reverse --res 40 80
```

This driver fixes the leads, span and indices. Its two-plane readout is specific to discrete TE propagation in straight leads. Check the raw mode monitor, spatial shifts, reciprocity and convergence before comparing small losses. For other wavelengths, materials or multiphysics applications the independent validation must reproduce the actual experiment.
