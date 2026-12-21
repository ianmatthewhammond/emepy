from dataclasses import replace
import json

import numpy as np
import pytest

from emepy import (
    Blueprint,
    Campaign,
    ElementTE,
    Evaluator,
    Experiment,
    Fundamental,
    Graph,
    Limits,
    Mesh,
    ModeTarget,
    Search,
)
from emepy.evolution import evolution

pytestmark = pytest.mark.fast
seed = Blueprint("shape", [[0.44]], [0.8])
shape = Blueprint("shape", [[0.40], [0.52]], [0.25, 0.55])
density = Blueprint("density", [[0.21, 0.15, 0.5, 0.8], [0.28, 0.95, 0.74, 0.6]], [0.4, 0.4])
small = Mesh(8, cells=3)
grids = (Mesh(6, cells=3), small, Mesh(10, cells=3))


def test_coordinates():
    rows = [[0.44]]
    d = Blueprint("shape", rows, [0.8])
    rows[0][0] = 0.5
    assert seed == d == Blueprint(**json.loads(json.dumps(d.data())))
    for args in [
        ("other", [[0.5]], [0.1]),
        ("shape", [[0.4, 0.4]], [0.1]),
        ("density", [[1.1]], [0.1]),
        ("shape", [[np.nan]], [1]),
        ("shape", [[0.4]], [0]),
        ("density", [], []),
    ]:
        with pytest.raises(ValueError):
            Blueprint(*args)


@pytest.mark.parametrize("device", [shape, density])
def test_solver_specialization_and_complex_pullback(device):
    ev = Evaluator(mesh=small)
    g, ops = ev.explicit(device)
    s = Graph.from_json(g.to_json()).run(ops, device=device)["exterior"].s
    m = ev.model
    sol = m.solve(device)
    np.testing.assert_allclose(s, sol.s, atol=2e-12)
    g = Graph.from_json(ev.recipe(device).to_json())
    assert g.run(ev.registry(device), device=device)["measurement"] == ev(device)
    rng = np.random.default_rng(127)
    seed = rng.normal(size=s.shape) + 1j * rng.normal(size=s.shape)
    grad = m.pullback(sol, m.layers(device)[1], seed)
    v = rng.normal(size=len(device.x))
    h = 1e-6
    ds = (
        m.solve(device.with_x(device.x + h * v)).s - m.solve(device.with_x(device.x - h * v)).s
    ) / (2 * h)
    np.testing.assert_allclose(grad @ v, (seed * ds).real.sum(), atol=1e-6)
    with pytest.raises(ValueError):
        m.pullback(sol, m.layers(device)[1], seed[1:])


def test_shape_and_aligned_tiles_are_identical_and_smooth():
    e = Evaluator(mesh=Mesh(10), objective=Fundamental(weight=0.3))
    d = seed.with_x([0.4])
    tiles = Blueprint("density", [[0, 1, 1, 0]], [0.8])
    np.testing.assert_allclose(e.model.solve(d).s, e.model.solve(tiles).s, atol=2e-11)
    slopes = [(e(d.with_x([0.4 + h])).loss - e(d).loss) / h for h in (1e-6, -1e-6)]
    np.testing.assert_allclose(slopes, e(d).gradient[0], atol=2e-5)


def test_parity_and_odd_mode_objective():
    e = Evaluator(mesh=small, objective=ModeTarget())
    assert abs(e(seed).loss - 1) < 1e-12
    r = e(density)
    assert r.loss < 0.999
    h = 1e-6
    fd = (e(density.with_x(density.x + h)).loss - e(density.with_x(density.x - h)).loss) / (2 * h)
    np.testing.assert_allclose(sum(r.gradient), fd, atol=1e-6)


def test_guard_and_footprint(tmp_path):
    with Campaign(
        seed, meshes=grids, search=Search(steps=1, batch=1), limits=Limits(power=0, gradient=0)
    ) as c:
        assert c.best() is None
        assert "gradient" in c.records[0]["flags"]
        with pytest.raises(ValueError, match="footprint"):
            c.submit("bad", seed.replace(lengths=[1.0]))
        with pytest.raises(ValueError, match="parent"):
            c.submit("bad", seed, parent=2)
        m = c.models[0](seed)
        assert {"port count", "gain", "reciprocity"} <= set(
            c.limits.check([m, replace(m, max_power=1.4, ports=(1, 2), reciprocity=0.01)])
        )
    with pytest.raises(ValueError, match="finer"):
        Campaign(seed, meshes=(small, small, small))


def test_campaign_online_policy_resume_and_budget(tmp_path):
    db = tmp_path / "c.db"
    opts = dict(
        path=db,
        meshes=grids,
        search=Search(batch=1, steps=2),
        budget=3,
        limits=Limits(power=0.1, gradient=0.2),
    )
    with Campaign(seed, **opts) as c:
        assert len(c.ask()) == 1
        calls = []

        def watch(d, m):
            calls.append((d, m))
            return False

        first = list(c.run(1, policy=lambda export: [("custom", shape)], observe=watch))[0]
        assert len(calls) == 1 and len(first["probes"]) == 1
        assert c.best()["id"] == 1
        assert c.records[1]["design"] == first["design"]
    with Campaign(seed, **opts) as c:
        relaxed = Blueprint("density", [[0.5] * 8], [0.8])
        r = c.submit("new branch", relaxed, action="measure", parent=1)
        assert r["relaxed"] and c.best()["id"] != 2
        assert len(json.loads(json.dumps(c.export()))["trials"]) == 3
        assert not c.ask() and not list(c.run(9))
        with pytest.raises(RuntimeError):
            c.submit("extra", seed)
    for override in (
        {"spec": Experiment(wavelength=1.54)},
        {"revision": "stale"},
        {"objective": ModeTarget()},
    ):
        with pytest.raises(ValueError, match="context"):
            Campaign(seed, **opts, **override)


def test_incompatible_traces():
    a = ElementTE(mesh=small).layers(seed)[0][0]
    b = ElementTE(mesh=replace(small, stretch=0.9)).layers(seed)[0][0]
    with pytest.raises(ValueError, match="trace"):
        evolution(a, b)


def test_parity_specialization_guard():
    full = Evaluator(mesh=small)
    even = Evaluator(mesh=small, even=True)
    a, b = full(shape), even(shape)
    np.testing.assert_allclose(a.gradient, b.gradient, atol=1e-10)
    assert a.transmission == pytest.approx(b.transmission, abs=1e-12)
    with pytest.raises(ValueError, match="full domain"):
        even(density)
    with pytest.raises(ValueError, match="fundamental"):
        Evaluator(mesh=small, even=True, objective=ModeTarget())
    with Campaign(seed, meshes=grids, search=Search(steps=1, batch=1)) as c:
        r = next(c.run(1))
        assert r["even"] and "specialization" not in r["flags"]
        assert all(m["ports"] == [2, 3] for m in r["estimates"])
    with Campaign(seed, meshes=grids, objective=ModeTarget()) as c:
        assert c.fast is None


def test_data_only_boundary():
    from io import StringIO
    from emepy import TileRules
    from emepy.studio import serve

    d = Blueprint("density", [[1, 0, 1, 0, 0, 0, 0, 0]], [0.8])
    with Campaign(seed, meshes=grids, tile_rules=TileRules(), budget=2) as c:
        commands = [
            {"op": "ask"},
            {"op": "execute"},
            {"op": "inspect", "design": shape.data()},
            {"op": "measure", "reason": "detached island", "design": d.data()},
            {"op": "round"},
            {"op": "state"},
        ]
        out = StringIO()
        serve(c, [json.dumps(cmd) for cmd in commands], out)
        reply = [json.loads(v) for v in out.getvalue().splitlines()]
        assert [r["ok"] for r in reply] == [True, False, True, True, True, True]
        assert "tile rules" in reply[3]["result"]["flags"]
        assert len(reply[-1]["result"]["trials"]) == 2
        assert reply[4]["result"] == []


def test_failure_does_not_repeat_after_resume(tmp_path, monkeypatch):
    params = dict(path=tmp_path / "restart.db", meshes=grids, search=Search(steps=1, batch=1))
    with Campaign(seed, **params) as c:
        attempted = c.ask()[0][1]
        original = Evaluator.__call__

        def fail(ev, d):
            if d == attempted:
                raise ValueError("Channel near cutoff")
            return original(ev, d)

        monkeypatch.setattr(Evaluator, "__call__", fail)
        first = next(c.run(1))
        assert first["flags"] == ["failed:ValueError"] and not first["estimates"]
    with Campaign(seed, **params) as c:
        assert c.ask()[0][1] != attempted
        second = next(c.run(1))
        assert second["estimates"] and "boundary" in second
        assert second["boundary"]["ports"] == second["estimates"][-1]["ports"]


def test_binary_finish_and_separate_domain_check():
    from emepy import TileRules

    d = Blueprint("density", [[0, 0, 0.9, 0.9, 0.9, 0.9, 0, 0]], [0.8])
    with Campaign(
        seed,
        meshes=grids,
        search=Search(steps=0),
        tile_rules=TileRules(),
        limits=Limits(power=1, gradient=1),
    ) as c:
        a, b = list(c.run(1, policy=lambda state: [("relax", d)]))
        assert a["relaxed"] and b["action"] == "binary" and b["parent"] == a["id"]
        assert b["geometry"]["passed"] and not b["relaxed"]
        m = c.boundary.model.mesh
        assert m.extent > grids[-1].extent
        assert m.extent / m.elements == pytest.approx(grids[-1].extent / grids[-1].elements)
