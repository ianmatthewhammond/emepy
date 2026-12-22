"""Doubling and Bloch modes against the plain cascade."""

import numpy as np
import pytest

from emepy import CrossSection, Device, Graph, Vector
from emepy.periodic import _runs, bloch, scatter
from emepy.spectral import cascade

pytestmark = pytest.mark.fast
MODEL = Vector((7, 6), (1.6, 1.4), stretch=4., core=1.44, clad=1.44)


def strip(width):
    return CrossSection.strip(width, core=3.48, clad=1.44)


def test_runs_are_found():
    assert _runs(list("xababababy")) == [(0, 1, 1), (1, 2, 4), (9, 1, 1)]
    assert _runs(list("aaaaabcbcbcd")) == [(0, 1, 5), (5, 2, 3), (11, 1, 1)]
    assert _runs(list("abc")) == [(0, 1, 1), (1, 1, 1), (2, 1, 1)]


def test_doubling_equals_the_plain_cascade():
    a, b, c = (MODEL.modes(strip(w)) for w in (.46, .54, .5))
    rng = np.random.default_rng(4)
    for cell in ([a, b], [a], [a, b, c, b], [a, a, b]):
        spans = list(rng.uniform(0, .3, len(cell)))
        layers, lengths = [c, b, *cell * 13, a, a, c], [.2, *spans * 13, .1, .3]
        np.testing.assert_allclose(scatter(layers, lengths).s, cascade(layers, lengths).s, atol=1e-11)


def test_bloch_modes():
    a, b = (MODEL.modes(strip(w)) for w in (.46, .54))
    k = 2 * np.pi / 1.55

    def cell(x, y, period):
        from emepy.blocks import _cascade, _interface, _propagate
        parts = [_interface(x, y), _propagate(y, period / 2), _interface(y, x), _propagate(x, period / 2)]
        out = parts[0]
        for part in parts[1:]:
            out = _cascade(out, part)
        return out

    # An endless uniform guide keeps its index, folded into the first zone.
    same = bloch(cell(a, a, .2).s, a, .2, 1.55)
    assert same.index[0] == pytest.approx(a.beta[0].real / k) and same.loss[0] == pytest.approx(0, abs=1e-9)
    # At the Bragg period a long finite grating passes less light by the same factor per period.
    period = 1.55 / (a.beta[0].real + b.beta[0].real) * k
    wave = bloch(cell(a, b, period).s, a, period, 1.55)
    assert wave.loss[0] > .005 and abs(wave.index[0]) == pytest.approx(1.55 / (2 * period), rel=2e-3)
    power = [abs(scatter([a, *[b, a] * n, a], [period / 2] * 2 * n).s[a.count, 0]) ** 2 for n in (3000, 3001)]
    assert power[1] / power[0] == pytest.approx(1 - wave.loss[0], rel=1e-5)


def test_grating_blocks():
    g = Graph({"narrow": "width", "wide": "width", "half": "length", "period": "length"})
    index = dict(core=3.48, clad=1.44)
    g.add("a", "strip", "narrow", **index)
    g.add("b", "strip", "wide", **index)
    g.add("first", "linear_strip_taper", "narrow", "narrow", "half", slices=1, **index)
    g.add("cell", "repeat_device", "first", count=3)
    for name in "ab":
        g.add(f"m{name}", "strip_modes", dict(a="narrow", b="wide")[name], order=[6, 5], **index)
    g.add("in", "interface", "ma", "mb")
    g.add("over", "propagate", "mb", "half")
    g.add("out", "interface", "mb", "ma")
    g.add("back", "propagate", "ma", "half")
    g.add("x", "cascade", "in", "over")
    g.add("y", "cascade", "x", "out")
    g.add("z", "cascade", "y", "back")
    g.add("waves", "bloch_modes", "z", "period")
    out = Graph.from_json(g.output("cell", "waves").to_json()).run(narrow=.46, wide=.54, half=.1, period=.2)
    assert out["cell"].lengths == (.1,) * 3
    assert 2 < out["waves"]["index"][0] < 2.6 and len(out["waves"]["loss_per_period"]) == 2


def test_long_gratings_are_quick():
    device = Device([strip(.46)] + [strip(.54), strip(.46)] * 2000 + [strip(.46)], [.14, .14] * 2000)
    result = device.solve(excitation="te0", densities=(4,), tolerance=.5)
    assert 0 <= result.power() <= 1.001
