"""Compare matching complete parity sectors before specializing a design search."""

import json
import time
import numpy as np
from emepy import Blueprint, Evaluator, Mesh


def check(d, n, repeats=5):
    full, half = [
        Evaluator(mesh=Mesh(n, cells=max(4, n // 4)), even=even) for even in (False, True)
    ]

    def measure(model):
        t = []
        model(d)
        for i in range(repeats):
            # Warm fixed leads and graph, varying ALL inner widths every call.
            x = d.with_x(d.x + (0.0005 * (i + 1)))
            t0 = time.perf_counter()
            model(x)
            t.append(time.perf_counter() - t0)
        return np.median(t)

    a, b = full(d), half(d)
    s = full.model.solve(d)
    ids = np.r_[np.arange(0, a.ports[0], 2), a.ports[0] + np.arange(0, a.ports[1], 2)]
    z = half.model.solve(d).s
    error = np.max(abs(s.s[np.ix_(ids, ids)] - z))
    gerror = max(abs(np.subtract(a.gradient, b.gradient)))
    assert error < 1e-8 and gerror < 1e-8
    g, ops = full.explicit(d)
    exp = g.compile(ops)
    assert np.max(abs(exp(device=d)["exterior"].s - s.s)) < 1e-8
    t0, t1 = measure(full), measure(half)
    return dict(
        elements=n,
        device=d.data(),
        full=t0,
        even=t1,
        speedup=t0 / t1,
        complex_error=error,
        gradient_error=gerror,
    )


if __name__ == "__main__":
    import sys

    device = Blueprint(**json.load(open(sys.argv[1])))
    for n in (12, 20, 28):
        print(json.dumps(check(device, n)), flush=True)
