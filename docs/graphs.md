# Algorithms as composable graphs

An algorithm can be inspected, serialized and rewritten before evaluation. Each operation consumes named upstream values and produces one typed value. A graph with one output is itself an operation. A calibrated solver, a mathematical primitive, a fixed time loop and an evidence-backed approximation can coexist at different scales of the same computation.

## Build a device

This example uses a 460 nm guide, a wider section and an explicit return to the original guide. Distances are in µm. The low order makes this a quick graph experiment. Increase it and verify against a larger transverse window before drawing conclusions about an actual device.

```python
from emepy.graph import Graph

g = Graph({"lead": "width", "width": "width", "gap": "length"})
a = g.add("a", "modes", "lead", order=[5, 4])
b = g.add("b", "modes", "width", order=[5, 4])
step = g.add("step", "interface", a, b)
travel = g.add("travel", "propagate", b, "gap")
back = g.add("back", "interface", b, a)
ab = g.add("ab", "star", step, travel)
cell = g.add("cell", "star", ab, back)
ports = g.add("ports", "ports", cell)
g.add("T", "power", ports)
g.output("ports", "T")

text = g.to_json()
solve = Graph.from_json(text).compile()
result = solve(lead=.46, width=.54, gap=.159)
print(result["T"], result["ports"].s)
```

`compile` checks all edge types and operation signatures and binds Python callables. The CPU function executes the graph in declaration order. `g.run(...)` is a convenience for compiling and running once. A JSON recipe stores attributes, names and edges. It does not serialize callables, the registry or a model's private state. Bind a trusted registry at the destination. Treat computational cost and custom effects as part of the trust boundary when accepting generated recipes.

| Operation | Inputs | Output and semantics |
|---|---|---|
| modes | width | Strip modes including decaying channels. Attributes are Strip settings |
| interface | modes, modes | Network matching both tangential traces in the same space |
| propagate | modes, length | Network with outgoing phases in both directions |
| star | network, network | Network eliminating the internal waves including feedback |
| repeat | network | Closed-cell power with positive static count |
| ports | network | Ports restricted to propagating or selected exterior channels |
| power | ports | Squared magnitude of S[target, source]. Default input 0 and first right output |
| loop | state, optional invariants | Final state after a fixed count, possibly zero |

A network can also enter the graph directly. `Network(s, 2, 3)` describes an ordinary 5 × 5 complex matrix with two left and three right amplitudes. Integer counts assume the caller has already aligned basis order, normalization and reference plane. For modal ports a shared edge must refer to the same modes object. With independently solved bases, insert an interface. A custom mode operation can return an object exposing beta, e, h, count and an immutable trace_space marker. The marker identifies the shared transverse basis and wavelength. The interface checks markers for equality, including rejecting a tagged and an untagged input together. Trace compatibility remains the provider's responsibility when both markers are absent. See [the bridge examples](bridge.md) for Vector, periodic diffraction and Yee updates.

## Replace an operation, preserve a law

```python
from emepy.graph import Operation

single = Graph.from_json(text).output("T")
ops = {"device": single.operation(),
       "loss": Operation(("power",), "objective", lambda t: (1-t)**2)}
outer = Graph(g.inputs)
outer.add("transmitted", "device", "lead", "width", "gap")
outer.add("objective", "loss", "transmitted")
outer.output("objective")
print(outer.run(ops, lead=.46, width=.54, gap=.159))
```

Custom signatures can name new types. Validate custom dimensions and numerical invariants inside the provider. For a recurrent algorithm, pass a graph as the `body` attribute of `loop`. Its first input is the state, followed by invariant arguments. Its only output must have the state type. This separates algorithmic time stepping from simultaneous optical feedback, which the star operation resolves algebraically. Keep fixed-count GPU loops in a kernel supported by the selected backend. Python custom operations and SQLite transactions run on the host.

For fixed cross sections, `emepy.autodiff.lower(g, example={"lead": .46, "width": .54, "gap": .159}, dynamic=("gap",))` specializes the supported graph to the fixed modes and compiles a traceable array function. Pass only `gap` to the resulting function. Use JAX with x64 enabled, `jax.jit` for repeated runs and `jax.vmap` over independent lengths. A topology change, mode-count change or new fixed geometry calls for new specialization. A JAX-capable computation has no guaranteed speedup. Benchmark the actual target device, including data movement and compilation.

## Test candidate algorithms

A useful first search move is to collect powers of the same cell. Form a period by explicitly closing the cell in the same basis, including the return interface and any actual lead propagation distance. A contiguous self-cascade of 50 copies requires 49 star products. Binary doubling needs seven. Reordering solves changes roundoff and possibly conditioning, so compare complex output matrices on multiple designs. Preserve intermediate outputs when monitors or a loss use them.

```python
from emepy.graph import fold_periods

seq = Graph({"cell": "network"})
state = "cell"
for i in range(2, 51):
    state = seq.add(f"stage{i}", "star", state, "cell")
seq.output(state)
candidate = fold_periods(seq)
print(len(seq.nodes), len(candidate.nodes))  # 49, 1
```

The rewrite targets built-in star and repeat semantics. It cannot infer whether a replacement numerical method is physically valid. Agents should keep the baseline, candidate JSON, exact provider revision, cost on a specified machine, and numerical comparisons. A candidate that violates the invariant tests should not be selected on speed. For individual designs, compare complex amplitudes after phase alignment, derivatives and reflected power. Use a second discretization to test common model assumptions.

## Learn only where supported by evidence

`PowerOracle` is an opt-in host operation. It approximates a scalar power slice in one variable. The remaining inputs must be finite real scalars. The graph, caller-supplied physics revision, selected variable and all other input values partition the SQLite evidence. Include every hidden setting, code revision and provider identity in the revision string. The teacher must be deterministic and run full solves without recursive learner calls.

```python
from emepy.graph_learning import PowerOracle

oracle = PowerOracle(single, "width", "strip.sqlite",
                     revision="strip-example-v1", atol=1e-4, span=.05, audit_every=8)
for w in (.51, .52, .53, .54, .525):
    decision = oracle.ask(lead=.46, width=w, gap=.159)
    print(decision.source, decision.value, decision.uncertainty)
print(oracle.evidence(decision.event))
accepted = oracle.ask(lead=.46, width=.525, gap=.159, exact=True)
learned = {"device": oracle.operation(), "loss": ops["loss"]}
print(outer.run(learned, lead=.46, width=.525, gap=.159))
```

A query reuses a full-solve record if present. Otherwise it needs two exact samples on either side, all four spanning at most `span`. It predicts by linear interpolation of the middle two values. The larger residual from predicting each middle value from its neighbors is the local error indicator. Both endpoint extrapolation and values outside the physical unit interval trigger exact evaluation. This policy assumes passive, power-normalized single-channel objectives. The exact solver's output is never clipped.

Only true solves train the model. Every Nth eligible prediction is replaced by a full-solve audit. A failed audit disables interpolation for that entire context, including after restart. `exact=True` requires a full result or a previously stored exact observation. It may expose a missed feature, even with zero estimated error. Inspect `eme_event`, `eme_context` and `eme_sample` for the decision history. SQLite serializes decision writes. Full solves run outside the write lock, so concurrent misses can duplicate a solve. A completed solve rechecks the context before inserting its sample. The example store targets local experiments.

**A smooth-looking neighborhood can hide a resonance.** Four Fabry–Pérot transmission peaks can all equal one and completely miss a valley. Enforce physics-informed locality, verify accepted solutions exactly and reserve independent checks for ranking proposed algorithms. Avoid differentiating through a discrete lookup or feeding interpolated values back as truth. The present approximator learns one scalar power. It supplies no complex phase, mode or gradient model.

## Learning a physical operator and choosing an algorithm

There is a second level of learning in `emepy.learned`. The fitted model approximates both symmetric transverse Maxwell operators as functions of width. It solves for the modes using the fitted operators. The fit has a derivative, and a distinct mode basis and interface solve are still computed at each width. Its training data include P, Q and their width derivatives. Training and storage remain outside the gradient path.

```python
from emepy import Strip
from emepy.learned import train

m = Strip((5, 4))
fit = train(m, (.44, .70), "context.db", revision="closed-v1")
print(fit.accepted, fit.trials, fit.new_samples)
ops = {"fitted": fit.operation()}
```

A `fitted` node takes a width and returns modes. The basis metadata match `modes` with the same Strip settings. Keep the fixed solver settings, training interval, tolerances and model revision next to the graph JSON as in the example below. The operation registry is part of the experiment. A graph recipe alone does not describe or authenticate a custom implementation.

Increasing-order Chebyshev interpolation uses reference solves at interleaved points to check maximum absolute matrix-entry and derivative errors. A failed check supplies extra training data for the next degree. The solver uses its exact teacher outside the fitted interval or if no degree meets the requested tolerance. Repeated runs can reuse samples in SQLite. The store is keyed by model configuration, revision and width. Choose the revision to reflect the numerical implementation. Use a new revision when changing it.

Run `python validation/design_search.py --out /tmp/emepy-search` with the package installed. This generates and evaluates four candidates for a 16-period device. It checks every complex exterior coefficient and the change in those coefficients with width at four cases. It times eligible candidates and checks the winner on a separate design. The alternatives include the explicit cascade, binary doubling and two levels of operator accuracy. A fit can pass at the operator level and still fail at the final device, particularly after many periods. Exact baseline means the same finite discretization throughout this comparison. No comparison to an external solver enters the search. This is a limited, reproducible search space, not unrestricted code generation.

## Adaptive harmonics

For an open vector device, use a sequence of candidate harmonic orders. Inspect the returned convergence flag and retained history. Repeat with a second physical domain size.

```python
from emepy import Vector
from emepy.refinement import refine

history = refine(Vector(), [.46, .54, .46], [.159],
                 [(8,7),(10,9),(12,11),(14,13),(16,15)], variable=0)
print(history.converged, history.order, history.reason)
```

The local criterion checks changes in fundamental transmission and reflection, guided port counts, coefficient gain and optionally an interior width slope. A change in absorption strength must also pass before the search can stop. A stable finite basis can still share a systematic error across several nearby discretizations. Small reflected waves and near-cutoff modes deserve independent tests.
