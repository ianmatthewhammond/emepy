"""Optional layout tests. Run with pytest -m layout."""
import numpy as np
import pytest

pytestmark = pytest.mark.layout

INDICES = {"si": 3.48, "sio2": 1.44}


@pytest.fixture
def gf():
    module = pytest.importorskip("gdsfactory")
    module.gpdk.get_generic_pdk().activate()
    return module


def read(gf, component, **kwargs):
    from emepy.layout import from_component

    return from_component(component, gf.pdk.get_layer_stack(), indices=INDICES,
                          cells=2, vertical_walls=True, **kwargs)


@pytest.mark.parametrize("kind", ["straight", "taper"])
def test_manual_vs_gds(gf, kind, tmp_path):
    from emepy import EME, MSEMpy, Layer
    from emepy.layout import named_s

    if kind == "straight":
        device = gf.components.straight(length=2, width=0.5)
        expected = [(0.5, 2)]
    else:
        device = gf.components.taper(length=2, width1=0.5, width2=1)
        expected = [(0.5, 0), (0.625, 1), (0.875, 1), (1, 0)]
    exported = device.dup()
    exported.name = f"{kind}_for_reimport"
    path = exported.write_gds(tmp_path / f"{kind}.gds", with_metadata=True)
    exported.name = f"source_{exported.name}"
    strip = read(gf, gf.import_gds(path))
    assert strip.planes == (0, 2)
    assert (strip.zmin, strip.thickness) == (0, 0.22)
    np.testing.assert_allclose(strip.sections, expected, atol=1e-14)
    layers = [
        Layer(MSEMpy(wl=1.55, width=w, thickness=0.22, num_modes=1, mesh=40,
                     core_index=3.48, cladding_index=1.44,
                     cladding_width=3, cladding_thickness=3), 1, 1.55, length)
        for w, length in expected
    ]
    manual = EME(layers=layers, quiet=True).s_parameters()[0]
    result, port_map = strip.solve(mesh=40)
    assert port_map == {"o1@0": 0, "o2@0": 1}
    pairs = named_s(result, port_map)
    restored = np.array([[pairs[src, dst] for src in port_map] for dst in port_map])
    np.testing.assert_array_equal(result, restored)
    print(kind, result, "maximum difference", np.max(np.abs(manual-result)))
    np.testing.assert_allclose(manual, result, atol=1e-8, rtol=0)


def test_rejections(gf):
    from emepy.layout import from_component

    c = gf.components.straight(length=2)
    with pytest.raises(ValueError, match="labels"):
        read(gf, c, ports=("o2", "o1"))
    with pytest.raises(ValueError, match="orientations"):
        read(gf, gf.components.bend_euler())
    with pytest.raises(ValueError, match="vertical_walls"):
        from_component(c, gf.pdk.get_layer_stack(), indices=INDICES)
    # Port dimensions in micrometres but polygon x extent in nanometres.
    bad = gf.Component()
    bad.add_polygon([(0, -0.25), (2000, -0.25), (2000, 0.25), (0, 0.25)], layer="WG")
    bad.add_ports(c.ports)
    with pytest.raises(ValueError, match="polygon"):
        read(gf, bad)


def test_sax(gf):
    try:
        sax = pytest.importorskip("sax")
    except RuntimeError as exc:
        if "AVX" not in str(exc):
            raise
        pytest.skip(str(exc))
    strip = read(gf, gf.components.straight(length=2, width=0.8))
    dense, ports = strip.solve(mesh=40, num_modes=2)
    assert ports == {"o1@0": 0, "o1@1": 1, "o2@0": 2, "o2@1": 3}
    from emepy.layout import named_s

    named = named_s(dense, ports)
    assert named == sax.sdict((dense, ports))
    restored, names = sax.sdense(named)
    order = [names[p] for p in ports]
    np.testing.assert_allclose(np.asarray(restored)[np.ix_(order, order)], dense,
                               atol=1e-8, rtol=0)
