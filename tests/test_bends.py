"""Bends against exact, independent and internal references."""

import json

import numpy as np
import pytest

from emepy import Block, CrossSection, Device, Graph, Vector, arc, euler
from emepy.gradient import power_gradient

pytestmark = pytest.mark.fast
GUIDE = CrossSection.strip(.6, .3, core=2.4, clad=1.44)


@pytest.mark.parametrize("radius, exact", [
    # Roots of the Bessel function condition for a slab with E along the slab.
    (3., 2.142917558467 + 6.76611e-04j),
    (2., 2.162867780136 + 5.704659e-03j),
])
def test_slab_bend_matches_bessel_functions(radius, exact):
    slab = CrossSection([Block((-.2, .2), (None, None), 2.4)], 1.6)
    model = Vector((28, 3), (2.0, .6), padding=(.8, .5) if radius > 2 else .5, stretch=3., symmetry=False,
                   core=1.6, clad=1.6)
    index = model.modes(slab.bent(1 / radius)).raw_beta / (2 * np.pi / 1.55)
    found = index[np.argmin(abs(index - exact))]
    assert found.real == pytest.approx(exact.real, abs=.004)
    assert found.imag == pytest.approx(exact.imag, rel=.12, abs=1e-5)


def test_loss_matches_fdtd():
    """Meep gives 0.787 at 20 pixels per µm for 4 µm, and 0.585 and 0.573 at 16 and 24 for 2.5 µm."""
    result = arc(GUIDE, 4.).solve(excitation="te0", port_modes=1, tolerance=.02)
    assert result.converged and result.power() == pytest.approx(.782, abs=.012)


def test_the_choice_of_axis_and_side_does_not_matter():
    """The same curve measured along another line, and its mirror image."""
    radius, shift = 3., .2
    options = dict(excitation="te0", port_modes=1, densities=(4,))
    turn = np.pi / 3
    device = arc(GUIDE, radius, 60.)
    a = device.solve(**options)
    other = GUIDE.bent(1 / (radius - shift), axis=shift)
    b = Device([GUIDE, other, GUIDE], [(radius - shift) * turn]).solve(**options)
    np.testing.assert_allclose(b.s, a.s, atol=1e-9)
    c = arc(GUIDE, radius, -60.).solve(**options)
    np.testing.assert_allclose(abs(c.s), abs(a.s), atol=1e-9)
    np.testing.assert_allclose(a.s, a.s.T, atol=1e-9)
    moved = arc(GUIDE.shifted(.7, -.1), radius, 60.).solve(**options)
    np.testing.assert_allclose(moved.s, a.s, atol=1e-9)
    # Nearly straight.
    gentle = Device([GUIDE, GUIDE.bent(1e-7), GUIDE], [2.]).solve(**options)
    straight = Device([GUIDE] * 3, [2.]).solve(**options)
    np.testing.assert_allclose(abs(gentle.s), abs(straight.s), atol=5e-3)


def test_euler_bends_turn_fully_and_lose_less():
    for p in (.4, 1.):
        bend = euler(GUIDE, 3., -90., p=p, slices=6)
        angle = sum(s.curvature * v for s, v in zip(bend.sections[1:-1], bend.lengths))
        assert np.degrees(angle) == pytest.approx(-90)
        assert max(abs(s.curvature) for s in bend.sections) <= 1 / 3 + 1e-12
    strip = CrossSection.strip(.5, core=3.48, clad=1.44)
    options = dict(excitation="te0", port_modes=1, densities=(5,))
    assert euler(strip, 2., slices=6).solve(**options).power() > arc(strip, 2.).solve(**options).power() + .01


def test_bends_as_data_and_blocks():
    bend = arc(GUIDE, 4.)
    assert Device(**json.loads(json.dumps(bend.data()))) == bend
    assert "curvature" not in GUIDE.data()
    g = Graph({"w": "width", "R": "length"})
    g.add("guide", "strip", "w", height=.3, core=2.4, clad=1.44)
    g.add("bend", "arc", "guide", "R", angle=45.)
    g.add("smooth", "euler_bend", "guide", "R", slices=3)
    out = Graph.from_json(g.output("bend", "smooth").to_json()).run(w=.6, R=4.)
    assert out["bend"] == arc(GUIDE, 4., 45.) and len(out["smooth"].lengths) == 6


def test_errors_explain_the_limits():
    with pytest.raises(ValueError, match="straight"):
        Device([GUIDE.bent(.2), GUIDE], [])
    with pytest.raises(ValueError, match="vector"):
        arc(GUIDE, 4.).solve("fd_modes")
    with pytest.raises(ValueError, match="too tight"):
        arc(GUIDE, .5).solve(excitation="te0", densities=(4,))
    with pytest.raises(ValueError, match="radius"):
        arc(GUIDE, 0.)


def test_gradient_through_a_bend():
    def build(x):
        guide = CrossSection.strip(x[0], .3, core=2.4, clad=1.44)
        return Device([GUIDE, guide.bent(x[1], axis=0.), GUIDE], [x[2]])

    x, options = [.62, .3, 2.], dict(density=4, step=1e-4)
    found = power_gradient(build, x, **options)
    for i, h in enumerate((1e-3, 1e-3, 1e-3)):
        ends = []
        for sign in (1, -1):
            moved = list(x)
            moved[i] += sign * h
            ends.append(power_gradient(build, moved, **options).power)
        assert found.slopes[i] == pytest.approx((ends[0] - ends[1]) / (2 * h), rel=.02, abs=2e-3)
