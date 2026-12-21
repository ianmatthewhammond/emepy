"""Search a planar scalar TE0 to TE1 converter. Print a JSONL trace to stdout."""

import json

import numpy as np

from emepy.blueprint import Blueprint
from emepy.element import ElementTE, Mesh
from emepy.experiment import Evaluator
from emepy.fabrication import TileRules
from emepy.search import Search
from emepy.targets import ModeTarget


def log(**row):
    print(json.dumps(row, allow_nan=False), flush=True)


def run():
    solver = Evaluator(mesh=Mesh(elements=12), objective=ModeTarget())
    seed = Blueprint("shape", [[0.44]], [0.6])
    search = Search(batch=2, steps=6, max_sections=6)
    rules = TileRules()
    log(label="config", solver=solver.config(), policy=search.config(), constraints=rules.config())
    history = []
    calls = 0

    def evaluate(plan):
        nonlocal calls
        calls += 1
        measurement = solver(plan)
        if (
            measurement.ports != (2, 3)
            or measurement.max_power > 1.001
            or measurement.reciprocity > 1e-8
        ):
            raise ArithmeticError("Check external ports, gain and reciprocity")
        return measurement.loss, measurement.gradient

    for j in range(6):
        proposals = search.propose(history) if history else [("start", seed)]
        for label, trial in proposals:
            best, losses = search.optimize(trial, evaluate)
            history.append((best, losses[-1]))
            log(round=j, label=label, design=best.data(), T=[1 - v for v in losses], calls=calls)
    best, _ = min(history, key=lambda pair: pair[1])
    binary, losses = search.polish(best, evaluate, trials=32)
    log(
        label="binary polish",
        design=binary.data(),
        T=[1 - v for v in losses],
        calls=calls,
        screen=rules.report(binary),
    )

    feasible = []
    for repair in rules.repairs(binary):
        clean, losses = search.polish(repair, evaluate, trials=80, feasible=rules)
        log(
            label="repair",
            start=repair.data(),
            design=clean.data(),
            T=[1 - v for v in losses],
            calls=calls,
            screen=rules.report(clean),
        )
        feasible.append((clean, losses[-1]))
    if not feasible:
        raise ArithmeticError("No admissible mask found within repair budget")
    screened, _ = min(feasible, key=lambda pair: pair[1])
    log(label="screened design", design=screened.data(), calls=calls)

    # Audit only after selection. Keep projection and repair as separate candidates.
    for name, plan in [
        ("relaxed", best),
        ("thresholded", search.project(best)),
        ("polished", binary),
        ("screened", screened),
    ]:
        for n in (12, 24, 40):
            m = ElementTE(mesh=Mesh(elements=n, cells=max(4, n // 4)))
            sol = m.solve(plan)
            if (sol.layers[0].count, sol.layers[-1].count) != (2, 3):
                raise ArithmeticError("Guided port count changed during refinement")
            log(
                label=name,
                n=n,
                T=abs(sol.s[3, 0]) ** 2,
                guided=float(sum(abs(sol.s[:, 0]) ** 2)),
                R=float(sum(abs(sol.s[:2, 0]) ** 2)),
                R0=float(abs(sol.s[0, 0]) ** 2),
                sigma=float(np.linalg.norm(sol.s, ord=2)),
            )


if __name__ == "__main__":
    run()
