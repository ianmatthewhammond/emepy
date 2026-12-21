# Choosing the geometry while optimizing it

Consider a 600 nm planar transformer from the even fundamental mode to the first odd mode. Any sequence of centered, mirror-symmetric widths has zero conversion by symmetry. At a symmetric design the derivative of the odd *power* also vanishes in the larger space of free material tiles. Width refinement alone cannot solve this problem.

The example [validation/crossing.py](../validation/crossing.py) demonstrates how to escape this stationary point. Its outer policy proposes a different representation. Its inner solver adjusts continuous values with the topology held fixed. After a batch fails to improve the incumbent, one explicit tile change breaks the symmetry. The next gradient now has a useful direction.

## Run the example

From the source checkout with the CPU dependencies installed, run

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python validation/crossing.py > converter.jsonl
```

Each row records a configuration, proposal outcome or replay. The objective uses the power of the second right-going guided mode from the first left input. For this example `1 - measurement.loss` gives that power. The `measurement.transmission` and `reflection` fields always refer to the fundamental. Check mode identity if changing the leads, polarization or wavelength.

Here is the proposal loop alone.

```python
from emepy.blueprint import Blueprint
from emepy.element import Mesh
from emepy.experiment import Evaluator
from emepy.search import Search
from emepy.targets import ModeTarget

policy = Search(batch=2, steps=6, max_sections=6)
solver = Evaluator(mesh=Mesh(elements=12), objective=ModeTarget(target=1))

def evaluate(device):
    measured = solver(device)
    return measured.loss, measured.gradient

seed = Blueprint("shape", [[0.44]], [0.6])
history = [(seed, evaluate(seed)[0])]
for _ in range(5):
    for reason, candidate in policy.propose(history):
        device, accepted = policy.optimize(candidate, evaluate)
        history.append((device, accepted[-1]))

best, loss = min(history, key=lambda item: item[1])
```

For a controller that needs to observe each step, consume `policy.iterate(candidate, evaluate)`. Each yield contains the current immutable design and loss. Breaking the loop stops the local search. A controller may choose a different edit after inspecting these measurements. The built-in proposal policy is deterministic. It ranks observed losses and prioritizes fresh section layouts. It assumes a single objective, footprint and search fidelity throughout the history. An external controller can use `Campaign` to record trials, provide a policy callback and compare finer meshes separately.

## Contracts and limits

* Shape coordinates are full widths in µm. A density row represents equal-width transverse tiles from negative to positive x. Converting a centered shape to density uses the fractional overlap of each tile with the core. Fractional mixtures are optimization variables.
* Structural edits include section splits, length-weighted merges, boundary shifts, a linear restart and changes between widths and free tiles. They preserve total length and enforce a minimum section length. Shape width bounds apply only to shape coordinates. Density has box constraints from zero to one.
* The local solver minimizes a real scalar. It expects a finite real gradient in flattened row order. It projects the descent direction onto the active box, normalizes by the largest free derivative and requires a strict Armijo improvement. The initial point counts toward a maximum of `1 + steps * (backtracks + 1)` evaluations. Each step moves at most `step` times the parameter range. The absolute `gtol` suppresses tiny numerical slopes. Adjust it if changing loss units.
* `project` thresholds densities using an inclusive comparison. `polish` ranks single-tile flips by their first-order effect and recomputes the loss before accepting any improvement. It uses at most `1 + trials` evaluations, including the binary seed. The callback controls the numerical fidelity.

## Local fabrication checks

```python
from emepy.fabrication import TileRules

rules = TileRules(span=policy.span, leads=policy.leads, minimum=0.1)
binary, trace = policy.polish(best, evaluate, trials=32)
print(rules.report(binary))
for repaired in rules.repairs(binary):
    candidate, accepted = policy.polish(repaired, evaluate, trials=80, feasible=rules)
    assert rules(candidate)
```

The screen checks transverse and longitudinal tile pitch, checkerboard corner contacts, a single face-connected core and positive overlap with both leads. Repair enumerates the first feasible set of masks within a bounded number of bit flips. A cap on mask checks can truncate the set. It may be empty. Constrained polish requires a feasible initial projection. The screen does not enforce minimum lead overlap, lithographic bias, optical bandwidth, 3D geometry or a foundry rule deck.

On a CPU replay at 1.55 µm, the 12-element search took 43 evaluations through relaxed optimization, 76 after unconstrained binary polish and 125 after constrained repair. The 40-element replays below were held out from selection.

| Candidate | Odd output power | Reflected guided power |
|---|---:|---:|
| Relaxed density | 72.866% | 1.435% |
| Threshold at 0.5 | 61.151% | 8.716% |
| Binary polish | 67.361% | 4.283% |
| Screened repair | 60.684% | 2.953% |

The 67.361% mask has four disconnected core components and four corner contacts. It fails the screen. Two feasible repairs were found within two flips. Polishing both revealed that the repair with worse initial conversion produced the better final candidate. This is a single-wavelength planar experiment with a restricted search space. Numerical refinement and independent validation remain necessary for new designs.
