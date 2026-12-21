"""Run the shared example from a checkout with the installed emepy under test."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from emepy.graph import Graph
from emepy.spectral import sensitivity
from emepy.vector import Vector

spec = importlib.util.spec_from_file_location(
    "bridge", Path(__file__).resolve().parents[1] / "validation" / "bridge.py"
)
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)
pytestmark = pytest.mark.fast


def test_swapped_mode_operation_preserves_s_and_gradients():
    graph = Graph.from_json(bridge.layer_graph().to_json())
    for model, x, w, d in [
        (Vector(order=(7, 6), box=(1.6, 1.4)), 0.46, 0.54, 0.159),
        (bridge.Grating(), 1.25, 0.50, 0.26),
    ]:
        fn = graph.compile(bridge.provider(model))

        def solve(width, length):
            return fn(left=x, right=x, width=width, length=length)

        result = solve(w, d)
        numerical = model.solve([x, w, x], [d])
        np.testing.assert_allclose(result["ports"].s, numerical.s, rtol=0, atol=1e-10)
        g = sensitivity(model, [x, w, x], [d])
        h = 1e-6
        dw = (solve(w + h, d)["power"] - solve(w - h, d)["power"]) / (2 * h)
        dl = (solve(w, d + h)["power"] - solve(w, d - h)["power"]) / (2 * h)
        np.testing.assert_allclose([g.widths[0], g.lengths[0]], [dw, dl], atol=1e-7, rtol=0)


def test_rcwa_translation_and_direct_solver():
    graph = bridge.layer_graph()

    def solve(center):
        model = bridge.Grating(12, center=center)
        r = graph.run(ops=bridge.provider(model), left=1.25, right=1.25, width=0.5, length=0.26)
        s = r["ports"].s
        assert s.shape == (6, 6)
        np.testing.assert_allclose(s.conj().T @ s, np.eye(6), atol=1e-12)
        return np.stack([model.signed(out) for out in np.split(s[:, 0], 2)])

    delta = 0.6
    base = solve(0.08)
    factor = np.exp(-2j * np.pi * np.arange(-1, 2) * delta / 1.25)
    np.testing.assert_allclose(solve(0.08 + delta), base * factor, atol=1e-11, rtol=0)
    # Independent complex phases of every signed order with a 64 x 16
    # periodic finite-difference grid, plus two discrete lead planes.
    fd = bridge.direct_orders(bridge.Grating(), 0.5, 0.26, 64, 16)
    np.testing.assert_allclose(base, fd, atol=1.5e-3, rtol=0)


def test_uniform_film_fresnel():
    m = bridge.Grating()
    d = 0.26
    rho = (m.clad - m.core) / (m.clad + m.core)
    p = np.exp(1j * m.k * m.core * d)
    t = (1 - rho**2) * p / (1 - rho**2 * p**2)
    r = rho * (1 - p**2) / (1 - rho**2 * p**2)
    # Exactly zero slit is an analytic boundary limit, outside graph widths.
    sol = m.solve([m.period, 0.0, m.period], [d])
    np.testing.assert_allclose(sol.s[:, 0], [r, 0, 0, t, 0, 0], atol=1e-12)


def test_forbid_false_compatibility():
    a, b = bridge.Grating(), bridge.Grating(period=1.2)
    node = Graph(dict(a="modes", b="modes"))
    node.add("joined", "interface", "a", "b")
    node.output("joined")
    with pytest.raises(ValueError, match="trace spaces"):
        node.run(a=bridge.provider(a)["section"].fn(0.5), b=bridge.provider(b)["section"].fn(0.5))
    with pytest.raises(ValueError, match="cutoff"):
        bridge.Grating(wavelength=1.0, clad=1.5, period=2.0)


def test_optical_aliasing_triggers_audit(tmp_path):
    unguarded = list(bridge.aliasing_control(tmp_path / "wide.sqlite", phase_guard=False))
    assert unguarded[4]["uncertainty"] < 1e-8
    assert abs(unguarded[4]["value"] - unguarded[4]["reference"]) > 0.48
    assert [r["source"] for r in unguarded[4:]] == ["surrogate", "audit_failed", "quarantine"]
    narrow = list(bridge.aliasing_control(tmp_path / "local.sqlite", phase_guard=True))
    assert narrow[4]["source"] == "exact"
    assert narrow[4]["value"] == pytest.approx(narrow[4]["reference"])


def test_yee_graph_discrete_dispersion():
    loop, ops = bridge.yee_graph(count=1024, courant=0.75)
    initial = bridge.yee_mode(64, 5, 0.75)
    result = Graph.from_json(loop.to_json()).run(ops=ops, initial=initial)["final"]
    np.testing.assert_allclose(result, bridge.yee_mode(64, 5, 0.75, 1024), atol=1e-11, rtol=0)
    np.testing.assert_allclose(initial, bridge.yee_mode(64, 5, 0.75), atol=0, rtol=0)
    with pytest.raises(ValueError, match="Courant"):
        bridge.yee_step(initial, courant=1.01)
