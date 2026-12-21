"""A small algorithm search on a common physical device, with explicit acceptance tests.

Usage: python validation/design_search.py --out results_directory
"""

import argparse
from dataclasses import asdict
from pathlib import Path
import json
from statistics import median
from time import perf_counter

import numpy as np
from emepy.graph import Graph, fold_periods
from emepy.learned import train
from emepy import Strip


def design(periods=16, order=(5, 4)):
    g = Graph({"lead": "width", "width": "width", "length": "length"})
    a = g.add("a", "modes", "lead", order=order)
    b = g.add("b", "modes", "width", order=order)
    lr = g.add("lr", "interface", a, b)
    rl = g.add("rl", "interface", b, a)
    travel = g.add("travel", "propagate", b, "length")
    rest = g.add("rest", "propagate", a, "length")
    first = g.add("first", "star", lr, travel)
    body = g.add("body", "star", first, rl)
    cell = g.add("cell", "star", body, rest)
    chain = cell
    for j in range(1, periods):
        chain = g.add(f"pair{j}", "star", chain, cell)
    return g.output(g.add("exterior", "ports", chain))


def learned_nodes(graph):
    new = Graph(graph.inputs)
    for node in graph.nodes:
        if node.op == "modes":
            new.add(node.name, "fitted", *node.refs)
        else:
            new.add(node.name, node.op, *node.refs, **node.attrs)
    return new.output(*graph.outputs)


def experiment(out):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    baseline = design()
    fast = fold_periods(baseline)
    ref = baseline.compile()
    strip = Strip((5, 4))
    settings = dict(interval=(0.44, 0.70), revision="closed-v1", atol=1e-6, derivative_tol=1e-4)
    fit = train(strip, path=out / "context.db", **settings)
    assert fit.accepted
    reused = train(strip, path=out / "context.db", **settings)
    assert reused.new_samples == 0
    print(
        json.dumps(
            dict(
                new_samples=fit.new_samples,
                replay_new_samples=reused.new_samples,
                trials=[asdict(t) for t in fit.trials],
            )
        ),
        flush=True,
    )
    cases = [
        dict(lead=0.46, width=w, length=l)
        for w, l in [(0.53, 0.145), (0.543, 0.159), (0.61, 0.176), (0.583, 0.162)]
    ]
    references = [ref(**x)["exterior"].s for x in cases]

    def slope(fn, x):
        h = 1.0e-5

        def sample(d):
            return fn(**{**x, "width": x["width"] + d})["exterior"].s

        return (sample(h) - sample(-h)) / (2 * h)

    slopes = [slope(ref, x) for x in cases]
    strict = dict(settings, atol=1e-9, derivative_tol=1e-7)
    refined = train(strip, path=out / "context.db", **strict)
    assert refined.accepted
    print(
        json.dumps(
            dict(refit_new_samples=refined.new_samples, trials=[asdict(t) for t in refined.trials])
        ),
        flush=True,
    )
    records = []
    for label, graph, ops in [
        ("explicit", baseline, {}),
        ("doubled", fast, {}),
        ("fitted", learned_nodes(fast), dict(fitted=fit.operation())),
        ("refitted", learned_nodes(fast), dict(fitted=refined.operation())),
    ]:
        recipe = graph.to_json()
        (out / f"{label}.json").write_text(recipe)
        run = Graph.from_json(recipe).compile(ops)
        errors = [np.max(abs(run(**x)["exterior"].s - s)) for x, s in zip(cases, references)]
        diff = [np.max(abs(slope(run, x) - g)) for x, g in zip(cases, slopes)]
        timings = []
        for _ in range(5):
            start = perf_counter()
            for x in cases:
                run(**x)
            timings.append((perf_counter() - start) / len(cases))
        records.append(
            dict(
                name=label,
                operations=len(graph.nodes),
                seconds=median(timings),
                max_S=max(errors),
                max_dS=max(diff),
                eligible=bool(max(errors) < 1.0e-7 and max(diff) < 1.0e-4),
            )
        )
        print(json.dumps(records[-1]), flush=True)
    best = min((r for r in records if r["eligible"]), key=lambda r: r["seconds"])
    # A separate point not used in selection.
    choice = Graph.from_json((out / (best["name"] + ".json")).read_text())
    selected_model = refined if best["name"] == "refitted" else fit
    run = choice.compile(dict(fitted=selected_model.operation()))
    x = dict(lead=0.46, width=0.57123, length=0.16817)
    check = np.max(abs(run(**x)["exterior"].s - ref(**x)["exterior"].s))
    check_d = np.max(abs(slope(run, x) - slope(ref, x)))
    assert check < 1.0e-7 and check_d < 1.0e-4
    print(json.dumps(dict(selected=best["name"], holdout_S=check, holdout_dS=check_d)), flush=True)
    (out / "selection.json").write_text(
        json.dumps(
            dict(
                solver=asdict(strip),
                training=settings,
                refit=strict,
                selected=best["name"],
                reference="explicit",
                cases=cases,
                results=records,
                holdout=x,
                holdout_S=check,
                holdout_dS=check_d,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    experiment(ap.parse_args().out)
