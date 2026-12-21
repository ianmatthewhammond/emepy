"""Use --prepare to save FD arrays, then replay in an isolated Simphony environment."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from emepy.network import repeat, star
from emepy.simphony import _circuit, sampled_model


def measure(fn, runs=7):
    samples = []
    for i in range(runs + 1):
        t = perf_counter()
        fn()
        elapsed = perf_counter() - t
        if i:
            samples.append(1e3 * elapsed)
        else:
            first = 1e3 * elapsed
    return dict(
        first_ms=first, median_ms=float(np.median(samples)), min_ms=min(samples), max_ms=max(samples)
    )


def report(name, times):
    print(json.dumps({name: times}), flush=True)


def prepare(path):
    from emepy import EME, MSEMpy, Layer

    def device():
        return EME(
            [Layer(MSEMpy(1.55, w, 0.22, mesh=48), 1, 1.55, 0.159) for w in (0.46, 0.54)], num_periods=20
        )

    e = device()
    net = e.propagate()
    np.savez(
        path,
        cell=np.stack([p.s_params[0] for p in e.parts]),
        join=e.return_join.s_params[0],
        expected=net.s_params[0],
    )
    report("fresh_solve", measure(lambda: device().propagate()))
    report("cached_modes", measure(e.propagate))
    report("cached_device_export", measure(e.to_simphony, 31))
    report("network_export", measure(net.to_simphony, 101))
    model = net.to_simphony()
    report("component_query", measure(lambda: model(wl=[1.55]), 101))
    for n in (1, 2, 8, 16):
        s = np.eye(2 * n, dtype=complex)[None]
        ports = [f"p{k}" for k in range(2 * n)]
        report(f"export_{2*n}_ports", measure(lambda: sampled_model(1.55, s, ports), 101))


def cascade(parts, join, periods):
    cell = SimpleNamespace(
        s_params=star(star(parts[0], parts[1], 1), parts[2], 1)[None], left_ports=1, right_ports=1
    )
    result, _ = repeat(cell, SimpleNamespace(s_params=join[None]), periods)
    return result


def replay(path, backend="fg"):
    import jax
    import sax
    import simphony
    from simphony.classical import ClassicalSim

    report("versions", [simphony.__version__, sax.__version__, jax.__version__, backend])
    ports = ("left0", "right0")
    data = np.load(path)
    join, cell = data["join"], list(data["cell"])
    for periods in (1, 5, 20):
        seq = cell + [join, *cell] * (periods - 1)

        def solve():
            return cascade(cell, join, periods)

        expected = solve()
        if periods == 20:
            np.testing.assert_allclose(expected, data["expected"], atol=1e-10, rtol=0)

        def build():
            return _circuit([(s, 1) for s in seq], 1.55, ports, backend)

        def sim(model):
            c = ClassicalSim(ckt=model, wl=[1.55])
            c.add_laser("left0")
            c.add_detector("right0")
            return c

        def run(c):
            result = c.run()
            np.asarray(result.detectors["right0"].power)
            return np.asarray(result.sdict["right0"])

        compact = sim(sampled_model(1.55, expected[None], ports))
        explicit = sim(build())
        compact_times = measure(lambda: run(compact))
        explicit_times = measure(lambda: run(explicit))
        np.testing.assert_allclose(run(compact), expected[1, 0], atol=1e-9, rtol=0)
        np.testing.assert_allclose(run(explicit), expected[1, 0], atol=1e-9, rtol=0)
        sd = explicit.ckt()
        result = np.array([[np.asarray(sd[out, inp]).item() for inp in ports] for out in ports])
        err = float(np.max(np.abs(result - expected)))
        assert err < 1e-9
        report(
            str(periods),
            dict(
                instances=len(seq),
                error=err,
                compact=compact_times,
                explicit=explicit_times,
                circuit_build=measure(build, 3),
                array_assembly=measure(solve),
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--backend", default="fg")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.path)
    else:
        replay(args.path, args.backend)
