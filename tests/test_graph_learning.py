import sqlite3
import numpy as np
import pytest
from emepy.graph import Graph, Operation
from emepy.graph_learning import PowerOracle

pytestmark = pytest.mark.fast


def stack(order=(6, 5)):
    g = Graph({"lead": "width", "w": "width", "z": "length"})
    a = g.add("a", "modes", "lead", order=order)
    b = g.add("b", "modes", "w", order=order)
    ab = g.add("ab", "interface", a, b)
    p = g.add("phase", "propagate", b, "z")
    ba = g.add("ba", "interface", b, a)
    left = g.add("left", "star", ab, p)
    cell = g.add("cell", "star", left, ba)
    ports = g.add("ext", "ports", cell)
    t = g.add("T", "power", ports)
    return g.output(t)


def test_active_eme_learning(tmp_path):
    path = tmp_path / "learn.sqlite"

    def oracle(model="v1", tolerance=0.0001, span=0.1, g=None):
        return PowerOracle(
            g or stack(), "w", path, revision=model, atol=tolerance, span=span, audit_every=4
        )

    model = oracle()
    fixed = dict(lead=0.46, z=0.159)
    for x in [0.51, 0.52, 0.53, 0.54]:
        assert model.ask(**fixed, w=x).source == "exact"
    reused = oracle()
    result = reused.ask(**fixed, w=0.525)
    record = model.evidence(result.event)
    assert record["descriptor"]["fixed"] == fixed
    assert record["descriptor"]["revision"] == "v1"
    assert record["prediction"] == result.value
    assert result.source == "surrogate" and result.uncertainty < 0.0001
    expected = stack().run(**fixed, w=0.525)["T"]
    assert abs(result.value - expected) < 1e-4
    assert reused.ask(**fixed, w=0.52).source == "cache"
    assert reused.ask(lead=0.46, z=0.2, w=0.525).source == "exact"
    assert oracle("v2").ask(**fixed, w=0.525).source == "exact"
    assert oracle(g=stack((4, 3))).ask(**fixed, w=0.525).source == "exact"
    assert oracle(span=0.01).ask(**fixed, w=0.524).source == "exact"
    assert oracle(tolerance=0).ask(**fixed, w=0.526).source == "exact"
    assert reused.ask(**fixed, w=0.56).source == "exact"
    assert reused.ask(**fixed, w=0.525, exact=True).value == pytest.approx(expected)
    with sqlite3.connect(path) as db:
        assert db.execute("select count(*) from eme_context").fetchone()[0] == 4
        assert db.execute("select count(*) from eme_sample").fetchone()[0] == 11
        assert db.execute("select count(*) from eme_event").fetchone()[0] == 13


def test_unseen_resonance_trips_audit(tmp_path):
    calls = []

    def response(x):
        calls.append(x)
        return 0.2 + 0.7 * np.exp(-(((x - 2.5) / 0.01) ** 2))

    g = Graph({"x": "width"})
    g.add("t", "resonance", "x")
    g.output("t")
    ops = {"resonance": Operation(("width",), "power", response)}

    def make():
        return PowerOracle(
            g,
            "x",
            tmp_path / "res.sqlite",
            revision="v1",
            atol=0.01,
            span=5,
            audit_every=2,
            ops=ops,
        )

    model = make()
    for x in (1, 2, 3, 4):
        model.ask(x=x)
    outer = Graph({"x": "width"})
    outer.add("t", "learned", "x")
    got = outer.output("t").run({"learned": model.operation()}, x=2.3)
    assert got["t"] == 0.2 and len(calls) == 4
    audit = model.ask(x=2.5)
    assert audit.source == "audit_failed" and audit.value == pytest.approx(0.9)
    assert audit.prediction == 0.2 and audit.uncertainty == 0.0
    assert make().ask(x=2.4).source == "quarantine"
    assert make().ask(x=2.5).source == "cache"
    assert len(calls) == 6


def test_teacher_executes_outside_write_lock(tmp_path):
    import sqlite3
    from contextlib import closing

    p = tmp_path / "evidence.sqlite"

    def teacher(x):
        with closing(sqlite3.connect(p, timeout=0.01)) as db:
            db.execute("BEGIN IMMEDIATE")
            db.rollback()
        return 0.25

    g = Graph({"x": "width"})
    g.output(g.add("p", "physical", "x"))
    learner = PowerOracle(
        g,
        "x",
        p,
        revision="1",
        atol=0.001,
        span=0.05,
        ops={"physical": Operation(("width",), "power", teacher)},
    )
    assert learner.ask(x=0.6).value == 0.25
