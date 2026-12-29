import json
import warnings
from dataclasses import replace

import numpy as np
import pytest

from emepy import Block, CrossSection, Device, Port, Rectangle, Vector

pytestmark = pytest.mark.fast
INDEX = dict(core=3.48, clad=1.44)


def strip(width, x=0.0):
    return CrossSection.strip(width, x=x, **INDEX)


def taper(length, slices=8):
    widths = .5 + .5 * (np.arange(slices) + .5) / slices
    return Device([strip(.5), *map(strip, widths), strip(1.)], [length / slices] * slices)


def test_blocks_cover_and_average():
    section = CrossSection([Block((None, None), (None, -.11), 2.), Block((-.25, .25), (-.2, .11), 3.)], 1.)
    x, y = np.linspace(-1, 1, 24), np.linspace(-.8, .6, 19)
    n = section.average_index(x, y)
    # Compare with a fine midpoint average of the same picture.
    fine = 40
    xs, ys = (np.concatenate([a + (np.arange(fine) + .5) / fine * (b - a) for a, b in zip(e, e[1:])]) for e in (x, y))
    brute = np.where((abs(xs[:, None]) < .25) & (ys > -.2) & (ys < .11), 3., np.where(ys < -.11, 2., 1.))
    np.testing.assert_allclose(n, brute.reshape(23, fine, 18, fine).mean(axis=(1, 3)), atol=.06)
    np.testing.assert_allclose(n.min(), 1.)
    pixels = section.pixels((2., 1.6))
    assert pixels.epsilon.shape == (3, 4)
    assert set(np.unique(pixels.epsilon)) == {1., 4., 9.}
    assert CrossSection(**json.loads(json.dumps(section.data()))) == section


def test_section_matches_rectangle():
    model = Vector((5, 4), (1.6, 1.4), padding=.3, symmetry=False, **INDEX)
    a = model.operators(Rectangle(.5, .22, .06, -.03))
    np.testing.assert_allclose(a, model.operators(CrossSection.strip(.5, x=.06, y=-.03, **INDEX)), atol=1e-11)
    with pytest.raises(ValueError, match="cladding"):
        model.modes(CrossSection.strip(.5, core=3.48, clad=1.5))
    with pytest.raises(ValueError, match="symmetric"):
        replace(model, symmetry=(True, False)).modes(strip(.5, x=.1))


def test_symmetry_on_one_axis():
    shared = dict(box=(1.6, 1.4), padding=.3, **INDEX)
    sections, lengths = [strip(.5, x=.1), strip(.6), strip(.5)], [.1]
    full = Vector((6, 7), symmetry=False, **shared).solve(sections, lengths)
    half = Vector((6, 4), symmetry=(False, True), **shared).solve(sections, lengths)
    assert half.transmission == pytest.approx(full.transmission, abs=1e-9)


def test_guided_modes_do_not_decay():
    """A coarse basis used to lose 12% of the power over 40 µm."""
    device = taper(40.)
    model = Vector((8, 7), **INDEX)
    raw = replace(model, lossless=False).solve(device.sections, device.lengths)
    fixed = model.solve(device.sections, device.lengths)
    assert raw.transmission < .9 < .98 < fixed.transmission <= 1.
    assert fixed.layers[1].decay > 1e-5
    assert replace(model, lossless=False).modes(.5).beta[0].imag != 0


def test_reference_step_and_gap():
    """Both references come from a finer basis with a different window."""
    for device, reference in [
        (Device([strip(.5), strip(1.)], []), .898),
        (Device([strip(.46), strip(.54), strip(.46)], [.159]), .9965),
    ]:
        result = device.solve(excitation="te0")
        assert result.converged
        assert result.power() == pytest.approx(reference, abs=.005)
        assert np.linalg.norm(result.s, 2) < 1.002


def test_ports_json_and_methods():
    device = Device(**json.loads(json.dumps(taper(2., 3).data())))
    assert device == taper(2., 3)
    vector = device.solve(excitation="te0")
    with pytest.warns(RuntimeWarning, match="Port powers"):
        modes = device.solve("fd_modes", spacing=.05)
    assert modes.ports == ("left@0", "right@0") and not modes.converged
    assert abs(modes.power() - vector.power()) < modes.uncertainty
    # The coarse finite differences are 0.036 low. MPB gives 2.448 for this guide.
    assert vector.neff[0] == pytest.approx(2.448, abs=.002)
    assert modes.neff[0] == pytest.approx(2.448, abs=.05)
    json.dumps(vector.data(), allow_nan=False)


def test_rib_with_two_claddings():
    """Air above, oxide below. Compare two solvers that share only the geometry."""
    rib = CrossSection([
        Block((None, None), (0., None), 1.),
        Block((None, None), (0., .09), 3.48),
        Block((-.25, .25), (0., .22), 3.48),
    ], 1.44)
    device = Device([rib, rib], [])
    exact = device.solve(max_size=700, densities=(5, 6.5))
    modes = device.solve("fd_modes", spacing=.02)
    # Both approach 2.52 on finer bases and grids.
    assert exact.neff[0] == pytest.approx(2.52, abs=.04)
    assert modes.neff[0] == pytest.approx(2.52, abs=.02)


def test_stops_without_convergence():
    with pytest.warns(RuntimeWarning, match="tolerance"):
        result = taper(2., 2).solve(excitation="te0", densities=(3, 5), tolerance=1e-9)
    assert not result.converged and result.uncertainty > 1e-9
    with pytest.raises(ValueError, match="method"):
        taper(2., 2).solve("magic")
    with pytest.raises(ValueError, match="length"):
        Device([strip(.5), strip(.5)], [1.])


def test_separate_waveguide_ports():
    """Two guides far enough apart to be independent, seen one at a time."""
    def guide(side):
        return CrossSection.strip(.5, x=side * .75, **INDEX)

    both = CrossSection(guide(-1).blocks + guide(1).blocks, 1.44)
    ports = [Port(f"{side}{k}", side, guide(k * 2 - 1)) for side in ("left", "right") for k in (0, 1)]
    device = Device([both] * 3, [1.], ports=ports)
    assert Device(**json.loads(json.dumps(device.data()))) == device
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = [
            device.solve(excitation="te0", densities=(5, 6.5), tolerance=.02),
            device.solve("fd_modes", num_modes=2, spacing=.05),
        ]
    for result in results:
        assert result.ports == ("left0@0", "left1@0", "right0@0", "right1@0")
        np.testing.assert_allclose(abs(result.s) ** 2, np.eye(4)[[2, 3, 0, 1]], atol=.02)
        # Both guides are identical, so their phases agree.
        assert result.s[2, 0] == pytest.approx(result.s[3, 1], abs=.02)
    with pytest.raises(ValueError, match="both sides"):
        Device([both, both], [], ports=ports[:2])
    from emepy.blocks import _join, _reverse

    turned = _reverse(device)
    assert [(p.name, p.side) for p in turned.ports] == [
        ("right0", "left"), ("right1", "left"), ("left0", "right"), ("left1", "right")]
    renamed = Device(device.sections, device.lengths, ports=[replace(p, name=f"b{p.name}") for p in ports])
    assert [p.name for p in _join(device, renamed).ports] == ["left0", "left1", "bright0", "bright1"]
    with pytest.raises(ValueError, match="both devices"):
        _join(device, Device(device.sections, device.lengths))


def test_modes_method_never_claims_convergence():
    """With 60 thin slices the old check passed an answer that was 4% wrong."""
    device = taper(.5, 60)
    exact = taper(.5).solve(excitation="te0")
    with pytest.warns(RuntimeWarning, match="uncertain"):
        fast = device.solve("fd_modes", spacing=.06)
    assert fast.power() - exact.power() > .03
    assert fast.uncertainty > fast.power() - exact.power()
    assert exact.converged and not fast.converged
    assert not device.solve("fd_modes", spacing=.06, tolerance=.5).converged


def test_mode_signs_and_leads_do_not_depend_on_the_window():
    """TE1 has two equal lobes, so its sign must come from a place on the guide."""
    from emepy.vector import Vector

    signs = []
    for box, order, shift in (((2., 1.2), (9, 9), 0.), ((2.6, 1.2), (12, 9), .3), ((2.3, 1.4), (13, 10), -.2)):
        model = Vector(order, box, symmetry=False, core=1.44, clad=1.44)
        modes = model.modes(CrossSection.strip(1., x=shift, core=3.48, clad=1.44))
        ax, ay = model._axes
        fields = modes.h[: len(ax.k) * sum(ay.nonzero), : modes.count].real.T.reshape(modes.count, len(ax.k), -1)
        left = ax.values(np.array([shift - .25]), False)[:, 0]
        middle = ay.values(np.array([0.]), True)[:, 0]
        odd = 1  # TE1 follows TE0
        signs.append(np.sign(left @ fields[odd] @ middle))
    assert signs == [1.] * 3
    moved = CrossSection.strip(.45, x=.3, core=3.48, clad=1.44)
    assert moved.centered() == CrossSection.strip(.45, core=3.48, clad=1.44).centered()


def test_a_misplaced_stop_band_is_not_converged():
    """Two coarse runs with even waves both miss the stop band and agree on 99%. The answer is below 65%."""
    from emepy.device import _fringes

    period, n = .31773500464425225, 100
    device = Device([strip(.47)] + [strip(.53), strip(.47)] * n + [strip(.47)], [period / 2] * (2 * n))
    even = [Vector((n, n), (1.53, 1.22), stretch=4., **INDEX).solve(device.sections, device.lengths) for n in (4, 5)]
    assert min(s.transmission for s in even) > .95 and _fringes(*even[::-1]) > .3
    with pytest.warns(RuntimeWarning, match="uncertain"):
        result = device.solve(excitation="te0", densities=(3, 4))
    assert result.power() < .65 and not result.converged


def test_waves_gathered_at_the_walls():
    """The Bragg grating of the EMEPy paper, Optics Letters 47, 1383 (2022).

    MPB puts its stop band between 1.5419 and 1.5520 µm, for which coupled mode
    theory gives a reflection of 0.48. Even waves reach 0.17 with 300 functions.
    """
    sections = [strip(.46)] + [strip(.46), strip(.54)] * 50 + [strip(.54)]
    sections = [CrossSection.strip(b.blocks[0].x[1] * 2, core=3.4757, clad=1.4440224) for b in sections]
    result = Device(sections, [.159] * 100, 1.547).solve(excitation="te0", densities=(7, 8), tolerance=.05)
    assert result.power("left@0") == pytest.approx(.48, abs=.05)
    assert result.power() + result.power("left@0") == pytest.approx(1, abs=.01)
    # Walls change the basis, not the problem.
    walls = ((-.25, .25), (-.11, .11))
    a, b = (Vector((9, 8), (1.5, 1.2), stretch=4., walls=w, **INDEX) for w in (walls, ((), ())))
    fine = Vector((20, 18), (1.5, 1.2), stretch=4., **INDEX).modes(strip(.5)).beta[0].real
    assert abs(a.modes(strip(.5)).beta[0].real - fine) < abs(b.modes(strip(.5)).beta[0].real - fine) / 4
    # Ports next to each other rule out the symmetric basis, but not equal results.
    tips = [CrossSection.strip(.5, x=x, core=3.48, clad=1.44) for x in (-.4, .4)]
    pair = CrossSection(tips[0].blocks + tips[1].blocks, 1.44)
    ports = [Port("in", "left", strip(1.5)), Port("a", "right", tips[0]), Port("b", "right", tips[1])]
    with pytest.warns(RuntimeWarning):
        split = Device([strip(1.5), strip(1.4), pair], [.5], ports=ports).solve(excitation="te0", densities=(5,))
    assert split.power("a@0", "in@0") == pytest.approx(split.power("b@0", "in@0"), rel=1e-6)
    with pytest.raises(ValueError, match="symmetric"):
        Vector(walls=((.1,), ()))
    with pytest.raises(ValueError, match="inside the box"):
        Vector(walls=((-5., 5.), ()))


def test_weak_guides_get_a_wide_window():
    """The mode reaches far into the cladding. A 0.5 µm margin gives 0.995 with a claimed error of 0.002."""
    def thin(width):
        return CrossSection.strip(width, .15, core=2., clad=1.44)

    result = Device([thin(1.), thin(1.4)], []).solve(excitation="te0")
    assert result.converged
    assert result.power() == pytest.approx(.985, abs=.003)
    weak = CrossSection.strip(3., 1.5, core=1.46, clad=1.44)
    fiber = Device([weak] * 3, [5.])
    with pytest.raises(ValueError, match="larger margin"):
        fiber.solve(excitation="te0")
    result = fiber.solve(excitation="te0", densities=(1, 1.5), margin=4)
    assert result.converged and result.neff[0] == pytest.approx(1.4416, abs=.001)


def test_beating_modes_need_settled_phases():
    """A jog excites two modes, whose phase still moves between two coarse runs."""
    from emepy.device import _other_beats

    sections = [strip(1., .15), strip(1.), strip(1., .15)]
    a, b = (Vector((2 * n, n), (2.4, 1.4), symmetry=(False, True), **INDEX).solve(sections, [12.]) for n in (4, 5))
    assert max(np.max(abs(abs(s) ** 2 - abs(b.s) ** 2)) for s in _other_beats(b, a)) > .05
    for s in _other_beats(b, b):
        np.testing.assert_allclose(s, b.s, atol=1e-10)


def test_a_turning_point_is_not_convergence():
    """The loss of this tip passes a minimum, so two runs agree on 0.79. The answer is near 0.84."""
    device = Device([strip(.25), strip(.2)], [])
    with pytest.warns(RuntimeWarning, match="uncertain"):
        result = device.solve(excitation="te0", densities=(5.75, 6.5), tolerance=.015, margin=2., max_size=700)
    assert result.history[1]["change"] < .015 and not result.converged


def test_waves_with_a_slightly_negative_decay_stay_forward():
    """Turning one around gave 112% transmission and |S|² of 35."""
    def rib(width):
        return CrossSection([Block((None, None), (-.11, -.06), 3.48),
                             Block((-width / 2, width / 2), (-.11, .11), 3.48)], 1.44)

    device = Device([rib(.5), rib(.8)], [])
    with pytest.warns(RuntimeWarning):
        result = device.solve(excitation="te0", densities=(9.5,), margin=.8, max_size=1000)
    assert result.power() == pytest.approx(.984, abs=.003)
    assert np.linalg.norm(result.s, 2) < 1.002


def test_slabs_continue_past_the_window():
    """Ribs used to gain ports as the window grew, because their slab ended at its edge."""
    def rib(width):
        return CrossSection([Block((None, None), (0., .09), 3.48),
                             Block((-width / 2, width / 2), (0., .22), 3.48)], 1.44)

    result = Device([rib(.5), rib(.8)], []).solve(excitation="te0")
    assert result.converged and result.ports == ("left@0", "right@0")
    assert result.power() == pytest.approx(.988, abs=.003)
    from emepy.vector import slab_index
    # A symmetric 220 nm silicon slab, from the dispersion relation.
    n, k, d = slab_index(np.array([-1., 0., .22, 1.]), [1.44**2, 3.48**2, 1.44**2], 1.55), 2 * np.pi / 1.55, .22
    inside, outside = k * np.sqrt(3.48**2 - n**2), k * np.sqrt(n**2 - 1.44**2)
    assert np.tan(inside * d / 2) == pytest.approx(outside / inside, rel=.01)


def test_radiated_light_does_not_come_back():
    """With a weaker absorber this grating moved by 0.006 with the window, and looked converged at 0.960."""
    def bar(width):
        return CrossSection.strip(width, .478, core=2.4, clad=1.44)

    device = Device([bar(1.0555)] + [bar(1.1822), bar(1.0555)] * 24 + [bar(1.0555)], [.2867] * 48)
    powers = [device.solve(excitation="te0", densities=(5,), margin=m).power() for m in (.5, .75, 1.)]
    assert max(powers) - min(powers) < .0025


def test_walls_follow_guides_that_move():
    """Two S-bends with a 236 nm gap between them. MPB gives an index difference of 0.0149 at the gap."""
    from emepy.device import _Frame

    def pair(center):
        return CrossSection([Block((x - .25, x + .25), (-.11, .11), 3.4757) for x in (-center, center)], 1.444)

    centers = .368 + 1.6 * np.linspace(0, 1, 12)[::-1] ** 2
    device = Device([pair(v) for v in (*centers, .368, *centers[::-1])], [.25] * 11 + [10.] + [.25] * 11)
    frame = _Frame.around(device, .5)
    even = frame.model(5, "te0")
    shared = replace(even, order=(2 * even.order[0], even.order[1]), symmetry=(False, True))
    models = frame.follow(shared)
    assert len(set(models)) > 5
    beta = models[12].modes(frame.sections()[12]).beta[:2].real
    assert (beta[0] - beta[1]) * 1.55 / (2 * np.pi) == pytest.approx(.0149, abs=.0005)
    # A grating keeps one basis, so that its cells still repeat.
    grating = _Frame.around(Device([strip(.46), *[strip(.54), strip(.46)] * 9], [.16] * 17), .5)
    assert len(set(grating.follow(grating.model(5, "te0")))) == 1


def test_the_window_is_tested_where_it_fits():
    """A wide window at the final resolution can be too large. The one before shows the same effect."""
    device = Device([strip(.5), strip(.6)], [])
    free = device.solve(excitation="te0")
    sizes = [h["size"] for h in free.history]
    assert free.converged and sizes[-1] == max(sizes) and not free.history[-1].get("window_test_only")
    tight = device.solve(excitation="te0", max_size=sizes[-1] - 1)
    assert tight.converged and tight.history[-1]["window_test_only"]
    assert tight.power() == pytest.approx(free.power(), abs=.005)
    # Without room for any wider window the result stays unconfirmed.
    from emepy.device import _Frame

    narrow = len(_Frame.around(device, 1.2).model(5, "te0").modes(strip(.5)).beta)
    with pytest.warns(RuntimeWarning, match="uncertain"):
        result = device.solve(excitation="te0", max_size=narrow, margin=1.2, densities=(4.8, 5), tolerance=.05)
    assert not result.converged and result.history[-1]["error"] == "max_size reached"
