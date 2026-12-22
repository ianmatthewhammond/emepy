import numpy as np
import pytest

from emepy import Block, CrossSection, Device, Graph, Port
from emepy.gradient import Scattering, power_gradient

pytestmark = pytest.mark.fast
INDEX = dict(core=3.48, clad=1.44)


def strip(width, x=0.0):
    return CrossSection.strip(width, x=x, **INDEX)


def difference(solver, x, value, h=1e-5, count=None):
    x = np.asarray(x, float)
    steps = np.eye(len(x))[:count]
    return np.array([(value(solver.s(x + h * e)) - value(solver.s(x - h * e))) / (2 * h) for e in steps])


def test_widths_offsets_and_lengths():
    """One offset breaks the symmetry of the base design, one does not."""
    for offset in (0.0, .06):
        def build(p):
            return Device([strip(.5), strip(p[0], p[3]), strip(p[1]), strip(.6)], [p[2], .2])

        x = [.62, .7, .15, offset]
        solver = Scattering(build, x, density=4)
        rng = np.random.default_rng(3)
        n = len(solver.names)
        seed = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        exact = solver.pullback(x, seed)
        if offset == 0:
            # The even basis cannot represent a sideways move, whose slope is zero.
            assert exact[3] == pytest.approx(0, abs=1e-8)
            exact = exact[:3]
            expected = difference(solver, x, lambda s: np.sum(seed * s).real, count=3)
        else:
            expected = difference(solver, x, lambda s: np.sum(seed * s).real)
        np.testing.assert_allclose(exact, expected, atol=1e-6)


def test_shared_parameters_and_ports():
    """One number moves both guides of a coupler. Ports are single waveguides."""
    def guides(gap):
        c = (gap + .45) / 2
        return CrossSection([Block((s * c - .225, s * c + .225), (-.11, .11), 3.48) for s in (-1, 1)], 1.44)

    def one(side):
        return CrossSection((guides(1.2).blocks[(side + 1) // 2],), 1.44)

    ports = [Port(f"{end}{k}", end, one(2 * k - 1)) for end in ("left", "right") for k in (0, 1)]

    def build(p):
        return Device([guides(1.2), guides(p[0]), guides(1.2)], [p[1]], ports=ports)

    x = [.3, 2.]
    solver = Scattering(build, x, density=4)
    result = solver.power_gradient(x, "right1@0", "left0@0")
    row, column = solver.names.index("right1@0"), solver.names.index("left0@0")
    np.testing.assert_allclose(result.slopes, difference(solver, x, lambda s: abs(s[row, column]) ** 2), atol=1e-6)
    assert result.power == pytest.approx(abs(solver.s(x)[row, column]) ** 2)


def test_gradient_improves_a_taper():
    def build(w):
        return Device([strip(.5), *map(strip, w), strip(1.)], [.25] * len(w))

    x = np.linspace(.6, .9, 4)
    start = power_gradient(build, x, density=4)
    step = .01 * start.slopes / np.linalg.norm(start.slopes)
    better = Scattering(build, x, density=4).power_gradient(x + step)
    assert better.power - start.power == pytest.approx(.01 * np.linalg.norm(start.slopes), rel=.3)


def test_fixed_leads_are_required():
    with pytest.raises(ValueError, match="leads"):
        power_gradient(lambda p: Device([strip(p[0]), strip(.6), strip(.5)], [.1]), [.5], density=4)


def test_designs_must_stay_in_the_first_window():
    solver = Scattering(lambda p: Device([strip(.5), strip(p[0], p[1]), strip(.5)], [.2]), [.6, 0.], density=4)
    solver.s([1.0, 0.])
    with pytest.raises(ValueError, match="outgrew the window"):
        solver.s([1.2, 0.])
    with pytest.raises(ValueError, match="excitation"):
        solver.s([.6, .1])


def test_gradient_block():
    body = Graph({"w": "width", "L": "length"})
    body.output(body.add("d", "linear_strip_taper", "w", "w", "L", slices=1, core=3.48, clad=1.44))
    g = Graph({"w": "width", "L": "length"})
    g.output(g.add("g", "power_gradient", "w", "L", body=body, wrt=["L"], density=4))
    out = Graph.from_json(g.to_json()).run(w=.5, L=1.)["g"]
    assert out["value"] == pytest.approx(1, abs=1e-3) and out["slopes"]["L"] == pytest.approx(0, abs=1e-6)
