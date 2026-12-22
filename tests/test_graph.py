import json
import warnings
import numpy as np
import pytest
from emepy import graph as graphs
from emepy.blocks import Network, Ports
from emepy.device import CrossSection, Device, Result
from emepy.graph import Graph, Operation, Ref, catalog, fold_periods, kinds
from emepy.spectral import Strip
from emepy.network import star

pytestmark = pytest.mark.fast


def recipe(n):
    g = Graph({"left": "width", "right": "width", "length": "length"})
    a = g.add("a", "strip_modes", "left", order=[5, 4])
    b = g.add("b", "strip_modes", "right", order=[5, 4])
    ab = g.add("ab", "interface", a, b)
    ba = g.add("ba", "interface", b, a)
    p = g.add("p", "propagate", b, "length")
    q = g.add("q", "propagate", a, "length")
    section = g.add("section", "cascade", ab, p)
    returned = g.add("returned", "cascade", section, ba)
    cell = g.add("cell", "cascade", returned, q)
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
    g.add("s", "cascade", "a", "b")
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
    g.add("a", "strip_modes", "w", order=[4, 4])
    g.add("b", "strip_modes", "w", order=[4, 4], wavelength=1.53)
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
            g.add(name, "strip_modes", "left")
    with pytest.raises(ValueError, match="edge"):
        g.add("x", "strip_modes", "x")
    with pytest.raises(ValueError, match="count"):
        g.add("x", "repeat", "s", count=0)
    with pytest.raises(ValueError, match="schema"):
        Graph.from_json('{"schema":0}')
    with pytest.raises(ValueError, match="scalar"):
        recipe(2).run(left=0.4, right=0.5, length=np.nan)
    with pytest.raises(ValueError, match="inputs"):
        recipe(1).run()


def test_fold_periods_preserves_taps_and_operation_counts():
    g = Graph({"cell": "network", "a": "network"})
    state = "cell"
    for i in range(2, 17):
        state = g.add(f"n{i}", "cascade", state, "cell")
    g.add("device", "cascade", "n16", "a")
    g.output("n3", "device")
    optimized = fold_periods(g)
    assert [(n.name, n.op) for n in optimized.nodes] == [
        ("n3", "repeat"),
        ("n16", "repeat"),
        ("device", "cascade"),
    ]
    data = dict(
        cell=Network(np.array([[0.1, 0.4], [0.8, 0.2]]), 1, 1),
        a=Network(np.array([[0.1, 0.5], [0.7, 0.2]]), 1, 1),
    )
    for key, res in g.run(**data).items():
        np.testing.assert_allclose(optimized.run(**data)[key].s, res.s, atol=1e-10)


def test_every_block_is_described():
    blocks = catalog()
    known = set(kinds())
    json.dumps(blocks, allow_nan=False)
    for name, entry in blocks.items():
        assert entry["summary"], name
        assert len(entry["input_names"]) == len(entry["inputs"]), name
        for option, info in entry["options"].items():
            assert info["help"], (name, option)
            assert info.get("required") or "default" in info
        if "..." not in entry["inputs"]:
            assert {k for i in entry["inputs"] for k in i.split("|")} | {entry["output"]} <= known, name
    assert set(catalog(accepts="guided")) == {"guided_interface", "propagate"}
    assert "solve" in catalog(produces="result")
    assert "strip" in catalog(accepts="index")
    assert blocks["linear_strip_taper"]["input_names"] == ["left", "right", "length"]
    assert blocks["solve"]["options"]["method"]["choices"] == ["vector", "fd_modes"]


def cell(modes, interface, source, **options):
    """One recipe shape. Only the solver blocks differ."""
    g = Graph({"left": "width", "right": "width", "gap": "length", "wl": "wavelength"})
    for side in ("left", "right"):
        ref = side
        if source == "section":
            ref = g.add(f"{side}_section", "strip", side, core=3.48, clad=1.44)
        g.add(f"{side}_modes", modes, ref, wavelength=Ref("wl"), **options)
    g.add("enter", interface, "left_modes", "right_modes")
    g.add("middle", "propagate", "right_modes", "gap")
    g.add("leave", interface, "right_modes", "left_modes")
    g.add("half", "cascade", "enter", "middle")
    g.add("whole", "cascade", "half", "leave")
    g.add("open", "ports", "whole")
    g.add("T", "power", "open")
    g.add("checks", "audit", "open")
    return Graph.from_json(g.output("T", "checks").to_json())


def test_three_solvers_from_one_recipe():
    at = dict(left=.46, right=.54, gap=.159, wl=1.55)
    solvers = [
        cell("strip_modes", "interface", "width", order=[8, 7], core=3.48, clad=1.44),
        cell("vector_modes", "interface", "section", order=[8, 7], symmetry=[True, True]),
        cell("fd_modes", "guided_interface", "section", box=[2.0, 1.4], spacing=.05),
    ]
    results = [g.run(**at) for g in solvers]
    for r in results:
        assert r["T"] == pytest.approx(.9965, abs=.006)
        assert r["checks"]["max_gain"] < 1.002
        assert r["checks"]["reciprocity_error"] < 1e-6


def test_sweep_and_gradient_reuse_fixed_work():
    body = cell("strip_modes", "interface", "width", order=[5, 4], core=3.48, clad=1.44)
    body.output("T")
    g = Graph({"left": "width", "right": "width", "gap": "length", "wl": "wavelength"})
    g.add("curve", "sweep", "left", "right", "wl", body=body, over="gap", values=[.1, .15, .2])
    g.add("slope", "finite_difference_gradient", "left", "right", "gap", "wl", body=body, wrt=["right", "gap"], step=1e-4)
    g = Graph.from_json(g.output("curve", "slope").to_json())
    at = dict(left=.46, right=.6, gap=.15, wl=1.55)
    out = g.run(**at)
    direct = [body.run(**{**at, "gap": v})["T"] for v in (.1, .15, .2)]
    np.testing.assert_allclose(out["curve"]["T"], direct, rtol=1e-12)
    from emepy.spectral import sensitivity
    exact = sensitivity(Strip((5, 4), core=3.48, clad=1.44), [.46, .6, .46], [.15])
    assert out["slope"]["value"] == pytest.approx(exact.value)
    np.testing.assert_allclose([out["slope"]["slopes"][k] for k in ("right", "gap")], [exact.widths[0], exact.lengths[0]], atol=1e-6)

    calls = []
    count = {"seen": Operation(("width",), "width", lambda w: calls.append(w) or w)}
    inner = Graph({"w": "width", "L": "length"})
    inner.add("seen", "seen", "w")
    inner.add("m", "strip_modes", "seen", order=[4, 4])
    inner.add("p", "propagate", "m", "L")
    inner.output("p")
    outer = Graph({"w": "width"})
    outer.output(outer.add("s", "sweep", "w", body=inner, over="L", values=[0., .1, .2, .3]))
    outer.run(count, w=.5)
    assert len(calls) == 1


def test_device_blocks_from_plain_data():
    g = Graph({"wl": "wavelength", "narrow": "width", "wide": "width", "L": "length"})
    g.add("si", "material", "wl", name="si")
    g.add("ox", "material", "wl", name="sio2")
    options = dict(core=Ref("si"), clad=Ref("ox"), wavelength=Ref("wl"), slices=2)
    g.add("up", "linear_strip_taper", "narrow", "wide", "L", **options)
    g.add("down", "reverse_device", "up")
    g.add("both", "join", "up", "down")
    g.add("solved", "solve", "both", excitation="te0", tolerance=.02)
    g.add("T", "power", "solved")
    g.add("quality", "uncertainty", "solved")
    g = Graph.from_json(g.output("both", "T", "quality").to_json())
    out = g.run(wl=1.55, narrow=.46, wide=.54, L=.3)
    assert out["both"].sections == out["both"].sections[::-1] and len(out["both"].lengths) == 4
    assert .98 < out["T"] <= 1.002 and out["quality"]["converged"]
    solve = Graph({"d": "device"})
    solve.output(solve.add("r", "solve", "d", excitation="te0", tolerance=.02))
    result = solve.run(d=json.loads(json.dumps(out["both"].data())))["r"]
    assert result.power() == pytest.approx(out["T"])


def test_errors_name_the_problem():
    g = Graph({"d": "device"})
    g.output(g.add("r", "reverse_device", "d"))
    for wrong in ({"sections": 3}, {"sections": [{"blocks": ["x"], "background": 1.44}] * 2, "lengths": []}):
        with pytest.raises(ValueError, match="data of a Device"):
            g.run(d=wrong)
    g = Graph({"w": "width"})
    g.output(g.add("m", "strip_modes", "w", resolution=3))
    with pytest.raises(TypeError, match="Options of strip_modes"):
        g.compile()
    g = Graph({"w": "width"})
    g.output(g.add("m", "strip_modes", "w"))
    with pytest.raises(ValueError) as error:
        g.run(w=5.)
    assert "graph node m (strip_modes)" in "".join(error.value.__notes__)
    with pytest.raises(ValueError, match="forward edge"):
        g.add("n", "strip_modes", "w", wavelength=Ref("later"))


def solved(wavelength=1.55, width=.5, neff=(2.5, 1.9, 2.5), symmetry=(False, False)):
    """A result with two modes on the left and one on the right."""
    leads = tuple(CrossSection.strip(w, .22, core=3.48, clad=1.44) for w in (width, .5))
    s, neff = np.array([[0, .1, .9], [.1, 0, .2], [.9, .2, 0]]), np.array(neff)
    return Result(s, ["left@0", "left@1", "right@0"], wavelength, "vector", True, 0., neff, leads=leads, symmetry=symmetry)


def test_every_level_uses_the_same_port_names():
    g = Graph({"r": "result"})
    g.add("net", "result_network", "r")
    g.add("open", "ports", "net")
    g.add("whole", "power", "r")
    g.add("part", "power", "open", source="right@0", out="left@0")
    out = g.output("open", "whole", "part").run(r=solved())
    assert out["open"].names == ("left@0", "right@0")
    assert out["whole"] == pytest.approx(.81) and out["part"] == pytest.approx(.81)
    g = Graph({"p": "ports"})
    g.output(g.add("T", "power", "p", out="top@0"))
    with pytest.raises(ValueError, match="Ports are .*left@0"):
        g.run(p=out["open"])
    with pytest.raises(ValueError, match="port names"):
        g.run(p=Ports(np.eye(2), ("left@0", "left@0")))


def test_solved_devices_connect_only_where_they_match():
    g = Graph({"a": "result", "b": "result"})
    g.add("na", "result_network", "a")
    g.add("nb", "result_network", "b")
    g.output(g.add("both", "cascade", "na", "nb"))
    assert g.run(a=solved(), b=solved())["both"].s.shape == (2, 2)
    with pytest.raises(ValueError, match="1.55 and 1.53"):
        g.run(a=solved(), b=solved(1.53))
    with pytest.raises(ValueError, match="equal cross-sections"):
        g.run(a=solved(), b=solved(width=.6))
    # A symmetric and a general solve share mode 0, unless it is a different mode.
    assert g.run(a=solved(), b=solved(symmetry=(True, True)))["both"].s.shape == (2, 2)
    with pytest.raises(ValueError, match="different modes"):
        g.run(a=solved(), b=solved(neff=(1.9, 1.7, 2.5)))


def test_cascade_of_solved_devices_keeps_the_interference():
    """TE0 and TE1 both arrive at the joint, from devices with different windows."""
    index = dict(core=3.48, clad=1.44)
    first = Device([CrossSection.strip(1., x=.3, **index)] + [CrossSection.strip(1., **index)] * 2, [1.5])
    for side in (1, -1):
        second = Device([CrossSection.strip(w, x=x, **index) for w, x in
                         ((1., 0.), (1., 0.), (1.6, .3 * side), (1., .3))], [1., .3])
        whole = Device(first.sections[:-1] + second.sections[1:], first.lengths + second.lengths)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a, b, c = (d.solve(excitation="te0", densities=(4, 5), tolerance=.05) for d in (first, second, whole))
        g = Graph({"a": "result", "b": "result"})
        g.add("na", "result_network", "a", modes_per_side=3)
        g.add("nb", "result_network", "b", modes_per_side=3)
        g.add("n", "cascade", "na", "nb")
        g.output(g.add("p", "ports", "n"))
        found = g.run(a=a, b=b)["p"].s
        np.testing.assert_allclose(abs(found[3:5, :2]) ** 2, abs(c.s[3:5, :2]) ** 2, atol=.08)


def test_options_are_checked_before_running():
    def build(op, *kinds, **options):
        g = Graph({f"i{k}": kind for k, kind in enumerate(kinds)})
        return g.output(g.add("n", op, *g.inputs, **options))
    with pytest.raises(ValueError, match="one of"):
        build("solve", "device", method="modes").compile()
    with pytest.raises(TypeError, match="ref"):
        build("strip", "width", core="silicon").compile()
    g = Graph({"w": "width"})
    g.output(g.add("n", "strip", "w", core=Ref("w")))
    with pytest.raises(TypeError, match="kind index"):
        g.compile()
    g = Graph({"w": "width", "wl": "wavelength"})
    g.output(g.add("n", "strip_modes", "w"))
    with pytest.raises(TypeError, match="ignores the wavelength"):
        g.compile()
    with pytest.raises(ValueError, match="whole value"):
        build("strip_modes", "width", box=[{"$ref": "i0"}, 2.])


# Written by the first version of the block names. Keep it unchanged.
OLD = {"schema": 1, "inputs": [["a", "guided"], ["b", "guided"]], "outputs": ["T"], "nodes": [
    {"name": "ab", "op": "guided_interface", "refs": ["a", "b"], "attrs": {"method": "admittance"}},
    {"name": "ba", "op": "guided_interface", "refs": ["b", "a"], "attrs": {}},
    {"name": "both", "op": "star", "refs": ["ab", "ba"], "attrs": {}},
    {"name": "open", "op": "ports", "refs": ["both"], "attrs": {}},
    {"name": "T", "op": "power", "refs": ["open"], "attrs": {}}]}


def test_saved_recipes_survive_renames_and_new_defaults(monkeypatch):
    with pytest.warns(DeprecationWarning, match="cascade"):
        g = Graph.from_json(json.dumps(OLD))
    g.compile()
    assert g.nodes[0].attrs == {"closure": "admittance"} and g.nodes[2].op == "cascade"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Graph.from_json(g.to_json())
    pinned = Graph.from_json(g.pinned().to_json())
    pinned.compile()
    assert pinned.nodes[1].attrs == {"closure": "dual"}
    assert pinned.nodes[4].attrs == {"source": "left@0", "out": "right@0"}
    with pytest.raises(ValueError, match="newer EMEPy"):
        Graph.from_json(json.dumps({**OLD, "schema": 99}))
    monkeypatch.setattr(graphs, "SCHEMA", 2)
    monkeypatch.setitem(graphs._MIGRATIONS, 1, lambda d: {**d, "schema": 2, "outputs": ["open"]})
    with pytest.warns(DeprecationWarning):
        assert Graph.from_json(json.dumps(OLD)).outputs == ("open",)
