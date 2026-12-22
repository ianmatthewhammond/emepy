"""Real gdsfactory components. Run with pytest -m layout and the layout extra."""

import json
import warnings

import numpy as np
import pytest

from emepy import Device, Graph
from emepy.layout import from_component, sdict

pytestmark = pytest.mark.layout
gf = pytest.importorskip("gdsfactory")
INDICES = {"si": 3.4757, "sio2": 1.444}


@pytest.fixture(autouse=True, scope="module")
def pdk():
    gf.gpdk.get_generic_pdk().activate()


def vertical():
    """The generic stack with vertical walls, which is symmetric and faster."""
    stack = gf.pdk.get_layer_stack().model_copy(deep=True)
    stack.layers["core"].sidewall_angle = 0
    return stack


def test_sections_follow_the_drawing():
    layout = from_component(gf.components.taper(length=4, width1=.5, width2=1), vertical(), indices=INDICES)
    device = layout.device(1.0)
    assert device.lengths == (1.0,) * 4 and [p.name for p in device.ports] == ["o1", "o2"]
    widths = [b.x[1] - b.x[0] for s in device.sections for b in s.blocks]
    np.testing.assert_allclose(widths, [.5, .5625, .6875, .8125, .9375, 1.], atol=2e-3)
    assert Device(**json.loads(json.dumps(device.data()))) == device
    straight = from_component(gf.components.straight(length=30), vertical(), indices=INDICES)
    assert len(straight.device(.5).lengths) == 1


def test_sidewalls_and_partial_etch():
    layout = from_component(gf.components.taper_strip_to_ridge(), indices=INDICES)
    blocks = layout.section(5.0).blocks
    slab = [b for b in blocks if b.y == (0.0, .09)]
    core = [b for b in blocks if b.y != (0.0, .09)]
    assert len(slab) == 1 and slab[0].x[1] - slab[0].x[0] > .5
    assert len(core) == 3
    # 10 degree walls, half the drawn width at half height.
    widths = [b.x[1] - b.x[0] for b in sorted(core, key=lambda b: b.y)]
    np.testing.assert_allclose(np.diff(widths), -2 * np.tan(np.radians(10)) * .22 / 3, atol=1e-5)
    assert widths[1] == pytest.approx(.5, abs=2e-3)


def test_coupler_matches_supermode_theory():
    length = 10.0
    layout = from_component(gf.components.coupler_straight(length=length, gap=.27), vertical(), indices=INDICES)
    result = layout.solve(tolerance=.02)
    assert result.converged and set(result.ports) == {"o1@0", "o2@0", "o3@0", "o4@0"}
    # Independent indices of the two supermodes, from finite differences.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        whole = Device(layout.device().sections[:1] * 2, []).solve("fd_modes", num_modes=2, spacing=.02, refine=False)
    even, odd = whole.neff[:2]
    crossed = np.sin(np.pi * (even - odd) * length / 1.55) ** 2
    assert result.power("o3@0", "o1@0") + result.power("o4@0", "o1@0") == pytest.approx(1, abs=.01)
    # Coarser runs of the full-vector solver pass the maximum and agree on 0.991.
    assert result.power("o4@0", "o1@0") == pytest.approx(1 - crossed, abs=.02)
    assert result.power("o3@0", "o1@0") == pytest.approx(crossed, abs=.02)


def test_slices_and_sax_names():
    layout = from_component(gf.components.taper(length=2, width1=.5, width2=.8), vertical(), indices=INDICES)
    result = layout.solve(tolerance=.01, slice_length=1.0)
    assert result.converged and .98 < result.power("o2@0", "o1@0") < 1.002
    assert any(h.get("slice_length") == .5 for h in result.history)
    s = sdict([result, result])
    assert set(s) == {(a, b) for a in ("o1", "o2") for b in ("o1", "o2")} and s["o1", "o2"].shape == (2,)
    assert abs(s["o1", "o2"][0]) ** 2 == pytest.approx(result.power("o2@0", "o1@0"))
    assert set(sdict(result, multimode=True)) == {(a, b) for a in result.ports for b in result.ports}


def test_small_features_are_never_skipped():
    """A hole shorter than half a slice was once missed twice, and the result reported as converged."""
    guide = gf.components.straight(length=2, width=.5)
    hole = gf.Component()
    hole.add_polygon([(1.1, 0), (1, .1), (.9, 0), (1, -.1)], layer=(1, 0))
    c = gf.Component()
    c << gf.boolean(guide, hole, "not", layer=(1, 0))
    c.add_ports(guide.ports)
    device = from_component(c, vertical(), indices=INDICES).device()
    assert any(len(s.blocks) == 2 for s in device.sections)
    # A smooth tooth without corners at the slice positions.
    short = from_component(gf.components.taper(length=1, width1=.5, width2=1.2), vertical(), indices=INDICES)
    result = short.solve(tolerance=.02, slice_length=5)
    fine = short.solve(tolerance=.02, slice_length=.125)
    assert result.power("o2@0", "o1@0") == pytest.approx(fine.power("o2@0", "o1@0"), abs=.02)
    with pytest.warns(RuntimeWarning, match="uncertain"):
        assert not short.solve("vector", tolerance=.02, slice_length=.5, min_slice=.4, densities=(4, 5)).converged


def test_material_above_the_core():
    stack = vertical()
    layers = {k: stack.layers[k] for k in ("core", "box", "clad")}
    layers["clad"].thickness = .22
    straight = gf.components.straight(length=1)
    with pytest.warns(UserWarning, match="air"):
        layout = from_component(straight, type(stack)(layers=layers), indices=INDICES)
    (above,) = [b for b in layout.cladding]
    assert above.y == (.22, None) and above.index == 1.0 and layout.background == INDICES["sio2"]
    layers["above"] = layers["clad"].model_copy(update=dict(zmin=.22, thickness=3., material="sin"))
    layout = from_component(straight, type(stack)(layers=layers), indices=INDICES | {"sin": 2.0})
    assert layout.background == 2.0 and [b.y for b in layout.cladding] == [(None, .22)]
    layers.pop("above"), layers.pop("clad")
    with pytest.raises(ValueError, match="Nothing fills"):
        from_component(straight, type(stack)(layers=layers), indices=INDICES)


def test_several_modes_per_port_start_at_the_fundamental():
    layout = from_component(gf.components.straight(length=1, width=1.), vertical(), indices=INDICES, port_modes=2)
    result = layout.solve(tolerance=.05)
    assert result.ports[:2] == ("o1@0", "o1@1") and result.symmetry == (False, False)
    assert result.neff[0] > result.neff[1] > 2.2


@pytest.mark.parametrize("name, message", [
    ("crossing", "do not face west or east"),
    ("grating_coupler_elliptical", "one facing"),
])
def test_unsupported_components_explain_why(name, message):
    with pytest.raises(ValueError, match=message):
        from_component(getattr(gf.components, name)(), indices=INDICES)


def test_bends_follow_their_middle_line():
    """The curve read from the outline agrees with the exact path, for both hands and both ends."""
    free = dict(allow_min_radius_violation=True)
    bend = gf.components.bend_euler(radius=5, **free)
    exact = from_component(bend, vertical(), indices=INDICES, path=gf.path.euler(radius=5, angle=90, p=.5, use_eff=True))
    traced = from_component(bend, vertical(), indices=INDICES)
    for layout in (exact, traced):
        device = layout.device(.5)
        assert sum(device.lengths) == pytest.approx(exact.curve.length, abs=2e-3)
        turned = sum(s.curvature * v for s, v in zip(device.sections[1:-1], device.lengths))
        assert np.degrees(turned) == pytest.approx(90, abs=1)
        widths = {round(b.x[1] - b.x[0], 3) for s in device.sections for b in s.blocks}
        assert widths <= {.499, .5, .501}
    a, b = ([s.curvature for s in v.device(1.).sections] for v in (exact, traced))
    np.testing.assert_allclose(a, b, atol=.012)
    # The second port of a right turn sees a left turn.
    down = gf.Component()
    ref = down << bend
    ref.dmirror_y()
    down.add_ports(ref.ports)
    assert min(s.curvature for s in from_component(down, vertical(), indices=INDICES).device().sections) < -.2
    s_bend = from_component(gf.components.bend_s(size=(11, 1.8)), vertical(), indices=INDICES).device()
    signs = [np.sign(s.curvature) for s in s_bend.sections if abs(s.curvature) > .02]
    assert signs[0] == 1 and signs[-1] == -1
    back = from_component(gf.components.bend_euler(radius=5, angle=180, **free), vertical(), indices=INDICES)
    assert np.degrees(back.curve.heading[-1] - back.curve.heading[0]) == pytest.approx(180, abs=1)
    with pytest.raises(ValueError, match="misses o2"):
        from_component(bend, vertical(), indices=INDICES, path=[(0, 0), (5, 0)])


def test_bend_loss_from_a_component():
    bend = gf.components.bend_circular(radius=3, allow_min_radius_violation=True)
    result = from_component(bend, vertical(), indices=INDICES, path=gf.path.arc(radius=3, angle=90)).solve(tolerance=.02)
    from emepy import CrossSection, arc
    guide = CrossSection.strip(.5, .22, core=INDICES["si"], clad=INDICES["sio2"])
    known = arc(guide, 3.).solve(excitation="te0", port_modes=1, tolerance=.02)
    assert result.converged and result.power("o2@0", "o1@0") == pytest.approx(known.power(), abs=.003)


def test_lossy_or_unknown_materials():
    straight = gf.components.straight(length=2)
    with pytest.raises(ValueError, match="all-angle"):
        from_component(gf.components.straight_all_angle(length=2), indices=INDICES)
    with pytest.raises(ValueError, match="lossless"):
        from_component(straight, indices={"si": 3.4 + .1j, "sio2": 1.44})
    heater = gf.components.straight_heater_metal(length=30)
    with pytest.warns(UserWarning, match="Left out"):
        assert [v.name for v in from_component(heater, indices=INDICES).levels] == ["core"]


def test_component_from_a_recipe():
    g = Graph({"wl": "wavelength"})
    g.add("drawn", "component", "wl", component="coupler_straight", settings=dict(length=3, gap=.3), indices=INDICES)
    g.add("solved", "solve_layout", "drawn", method="fd_modes", num_modes=2, tolerance=.05)
    g.add("through", "power", "solved", source="o1@0", out="o4@0")
    g.add("sections", "slice_layout", "drawn")
    out = Graph.from_json(g.output("through", "solved", "sections").to_json()).run(wl=1.55)
    assert out["through"] > .8 and len(out["sections"].ports) == 4
    bad = Graph({"wl": "wavelength"})
    bad.output(bad.add("x", "component", "wl", component="warp_drive"))
    with pytest.raises(ValueError, match="warp_drive"):
        bad.run(wl=1.55)


def test_agent_example():
    from emepy.agent import EXAMPLES, handle

    example = EXAMPLES["gdsfactory_component"]
    reply = handle(dict(op="run", recipe=example["recipe"], inputs=example["inputs"]))
    assert reply["ok"], reply
    assert reply["answer"]["verified"] and len(reply["answer"]["outputs"]["solved"]["ports"]) == 2
