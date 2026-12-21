import json
import numpy as np
import pytest
from emepy.graph import Graph, Network, Operation
from emepy.spectral import Strip
from emepy.network import star

pytestmark = pytest.mark.fast


def recipe(n):
    g = Graph({"left": "width", "right": "width", "length": "length"})
    a = g.add("a", "modes", "left", order=[5, 4])
    b = g.add("b", "modes", "right", order=[5, 4])
    ab = g.add("ab", "interface", a, b)
    ba = g.add("ba", "interface", b, a)
    p = g.add("p", "propagate", b, "length")
    q = g.add("q", "propagate", a, "length")
    section = g.add("section", "star", ab, p)
    returned = g.add("returned", "star", section, ba)
    cell = g.add("cell", "star", returned, q)
    whole = g.add("whole", "repeat", cell, count=n)
    ports = g.add("out", "ports", whole)
    g.add("transmission", "power", ports)
    return g.output("out", "transmission")


@pytest.mark.parametrize("periods", [1, 2, 5, 13])
def test_numeric_graph(periods):
    g = recipe(periods)
    text = g.to_json()
    r = Graph.from_json(text)
    assert json.loads(text) == json.loads(r.to_json())
    f = r.compile()
    for length in [0.0, 0.159]:
        got = f(left=0.46, right=0.54, length=length)
        ref = Strip((5, 4)).solve(
            [0.46] + [0.54, 0.46] * periods + [0.46], [length] * (2 * periods)
        )
        np.testing.assert_allclose(got["out"].s, ref.s, atol=1e-10)
        assert got["transmission"] == pytest.approx(ref.transmission)


def test_generic_network_and_basis_checks():
    g = Graph({"a": "network", "b": "network"})
    g.add("s", "star", "a", "b")
    g.add("out", "ports", "s")
    f = g.output("out").compile()
    rng = np.random.default_rng(737)
    a = Network(rng.normal(size=(3, 3)) * 0.1, 1, 2)
    b = Network(rng.normal(size=(5, 5)) * 0.1, 2, 3)
    res = f(a=a, b=b)["out"]
    np.testing.assert_allclose(res.s, star(a.s, b.s, 2))
    with pytest.raises(ValueError, match="bases"):
        f(a=b, b=a)
    with pytest.raises(ValueError, match="incompatible"):
        f(a=Network(a.s, 1, 4), b=b)
    g = Graph({"w": "width"})
    g.add("a", "modes", "w", order=[4, 4])
    g.add("b", "modes", "w", order=[4, 4], wavelength=1.53)
    g.add("s", "interface", "a", "b")
    with pytest.raises(ValueError, match="trace spaces"):
        g.output("s").run(w=0.5)
    g = Graph({"s": "network"})
    g.add("rep", "repeat", "s", count=3)
    with pytest.raises(ValueError, match="bases"):
        g.output("rep").run(s=a)


def test_loop_and_custom_types():
    step = Graph({"state": "field", "coefficient": "coefficient"})
    step.add("updated", "update", "state", "coefficient")
    step.output("updated")
    ops = {"update": Operation(("field", "coefficient"), "field", lambda x, c: x * c + 1)}
    for n in (0, 1, 8):
        g = Graph({"x": "field", "c": "coefficient"})
        g.add("y", "loop", "x", "c", body=step, count=n)
        h = Graph.from_json(g.output("y").to_json())
        assert h.run(ops, x=0, c=2) == {"y": 2**n - 1}
        with pytest.raises(ValueError, match="Unregistered"):
            h.compile()
        with pytest.raises(TypeError, match="state type"):
            h.compile({"update": Operation(("field", "coefficient"), "other", lambda x, c: x * c)})
    outer = Graph({"u": "field", "scale": "coefficient"})
    outer.add("v", "subgraph", "u", "scale")
    assert outer.output("v").run({"subgraph": h.operation(ops)}, u=0, scale=2)["v"] == 255


def test_bad_recipes_are_rejected_before_execution():
    calls = []
    g = Graph({"left": "width", "right": "width"})
    g.add("s", "spy", "left")
    g.add("bad", "propagate", "s", "right")
    with pytest.raises(TypeError, match="expected"):
        g.output("bad").run(
            {"spy": Operation(("width",), "modes", lambda x: calls.append(x))}, left=0.4, right=0.5
        )
    assert not calls
    for name in ("left", "s"):
        with pytest.raises(ValueError, match="Duplicate"):
            g.add(name, "modes", "left")
    with pytest.raises(ValueError, match="edge"):
        g.add("x", "modes", "x")
    with pytest.raises(ValueError, match="count"):
        g.add("x", "repeat", "s", count=0)
    with pytest.raises(ValueError, match="schema"):
        Graph.from_json('{"schema":0}')
    with pytest.raises(ValueError, match="scalar"):
        recipe(2).run(left=0.4, right=0.5, length=np.nan)
    with pytest.raises(ValueError, match="inputs"):
        recipe(1).run()


def test_fold_periods_preserves_taps_and_operation_counts():
    from emepy.graph import fold_periods

    g = Graph({"cell": "network", "a": "network"})
    state = "cell"
    for i in range(2, 17):
        state = g.add(f"n{i}", "star", state, "cell")
    g.add("device", "star", "n16", "a")
    g.output("n3", "device")
    optimized = fold_periods(g)
    assert [(n.name, n.op) for n in optimized.nodes] == [
        ("n3", "repeat"),
        ("n16", "repeat"),
        ("device", "star"),
    ]
    data = dict(
        cell=Network(np.array([[0.1, 0.4], [0.8, 0.2]]), 1, 1),
        a=Network(np.array([[0.1, 0.5], [0.7, 0.2]]), 1, 1),
    )
    for key, res in g.run(**data).items():
        np.testing.assert_allclose(optimized.run(**data)[key].s, res.s, atol=1e-10)
