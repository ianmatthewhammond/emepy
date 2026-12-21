"""Execute one proposal and log all search probes and a separate refinement."""

import argparse, json, time
from pathlib import Path
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor
from emepy.robust import Mask, Mesh, TRAIN, optimize, evaluate, constraints


def main():
    p = argparse.ArgumentParser()
    p.add_argument("proposal", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--elements", type=int, default=12)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--nominal", action="store_true")
    p.add_argument("--check", type=int, default=20)
    opt = p.parse_args()
    device = Mask(**json.loads(opt.proposal.read_text()))
    constraints(device)
    start = time.time()
    opt.output.mkdir(parents=True, exist_ok=False)

    def write(name, obj):
        (opt.output / name).write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n")

    def report(record):
        print(
            round(time.time() - start, 3),
            record["worst"],
            record["mean"],
            record["feasible"],
            flush=True,
        )

    mesh = Mesh(opt.elements, cells=max(4, opt.elements // 4))
    cases = ((1550, 0),) if opt.nominal else TRAIN
    write(
        "settings.json",
        dict(
            start=start,
            mesh=asdict(mesh),
            cases=cases,
            steps=opt.steps,
            check=opt.check,
            proposal=asdict(device),
        ),
    )
    with ProcessPoolExecutor(opt.workers) as pool:
        result = optimize(
            device, mesh=mesh, steps=opt.steps, cases=cases, pool=pool, observe=report
        )
        write("fit.json", result)
        write("mask.json", result["mask"])
        chosen = Mask(**result["mask"])
        constraints(chosen)
        refined = evaluate(chosen, Mesh(opt.check, cells=max(5, opt.check // 4)), pool=pool)
        write("training.json", refined)
        print(
            "refined",
            min(r["T"] for r in refined),
            [round(r["T"], 6) for r in refined],
            result["status"],
            time.time() - start,
            flush=True,
        )


if __name__ == "__main__":
    main()
