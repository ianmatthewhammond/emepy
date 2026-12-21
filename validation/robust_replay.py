"""Review rounded masks under a mesh schedule, independently from optimization."""

from pathlib import Path
import argparse
import hashlib
import json
import time
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor
from emepy.robust import Mask, Mesh, GRID, TRAIN, evaluate, constraints, snap_nm, summarize


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--elements", type=int, nargs="+", default=[24, 32])
    p.add_argument("--extend", action="store_true")
    p.add_argument("--snap", action="store_true")
    p.add_argument("--holdout", action="store_true")
    opt = p.parse_args()
    raw = opt.source.read_bytes()
    mask = Mask(**json.loads(raw))
    constraints(mask)
    if opt.snap:
        mask = snap_nm(mask)
    cases = GRID if opt.holdout else TRAIN
    meshes = [Mesh(n, cells=max(5, n // 4)) for n in opt.elements]
    if opt.extend:
        m = meshes[-1]
        meshes.append(
            Mesh(
                m.elements + 8,
                extent=1 + 8 / m.elements,
                cells=m.cells + 2,
                padding=1 + 2 / m.cells,
            )
        )
    opt.output.mkdir(parents=True, exist_ok=False)
    (opt.output / "mask.json").write_text(json.dumps(asdict(mask), indent=2) + "\n")
    with ProcessPoolExecutor(opt.workers) as pool:
        for i, m in enumerate(meshes):
            t = time.perf_counter()
            samples = evaluate(mask, m, cases, pool)
            stats = summarize(samples, cases)
            print(i, stats, round(time.perf_counter() - t, 2), flush=True)
            data = dict(
                input_sha256=hashlib.sha256(raw).hexdigest(),
                mask_sha256=hashlib.sha256((opt.output / "mask.json").read_bytes()).hexdigest(),
                mesh=asdict(m),
                design=asdict(mask),
                summary=stats,
                samples=samples,
            )
            (opt.output / f"level{i}.json").write_text(
                json.dumps(data, indent=2, allow_nan=False) + "\n"
            )


if __name__ == "__main__":
    main()
