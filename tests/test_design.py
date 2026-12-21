import numpy as np
import pytest
from emepy import Strip, Taper, EME, Si, SiO2
from emepy.geometries import DynamicRect2D, EMpyGeometryParameters, Waveguide
from emepy.optimization import Optimization

pytestmark = pytest.mark.fast
x = np.array([0.285, 0.5, 0.36, 1.0, 0.33, 1.5])


def test_profile_and_coordinates():
    taper = Taper(0.50, 0.76, 2.0, 7)
    p = x + np.array([0.0, 0.012, 0.0, 0.03, 0.0, -0.02])
    w, l, jac = taper.sample(p)
    nodes = np.r_[0.0, p[1::2], 2.0]
    area = np.trapezoid(np.r_[0.5, 2 * p[::2], 0.76], nodes)
    np.testing.assert_allclose(w[1:-1] @ l, area)
    for i, step in enumerate(np.eye(len(p)) * 1e-6):
        actual = (taper.sample(p + step)[0] - taper.sample(p - step)[0]) / 2e-6
        np.testing.assert_allclose(actual[1:-1], jac[:, i], atol=1e-9)
    for invalid in [[0.1], [-0.1, 1.0], [0.1, 3.0], [0.2, 1.0, 0.3, 0.5]]:
        with pytest.raises(ValueError):
            taper.sample(invalid)


def test_taper_adjoint_and_ascent():
    m = Strip((5, 4), (2.0, 1.6))
    t = Taper(0.5, 0.76, 2.0, 4)
    val, grad = t.value_and_grad(m, x)

    def power(y):
        return m.solve(*t.sample(y)[:2]).transmission

    for v in [*np.eye(6), *np.random.default_rng(19).normal(size=(3, 6))]:
        h = 1e-6
        np.testing.assert_allclose(
            v @ grad, (power(x + h * v) - power(x - h * v)) / (2 * h), atol=2e-6
        )
    hist = t.maximize(m, x, steps=3)
    assert len(hist) == 4 and hist[0][1] == pytest.approx(val)
    assert np.all(np.diff([v for _, v in hist]) > 0)
    np.testing.assert_array_equal(x, hist[0][0])


def setup_device():
    p = EMpyGeometryParameters(
        x=np.linspace(-1.3, 1.3, 21), y=np.linspace(-1, 1, 19), accuracy=1e-11
    )
    shape = DynamicRect2D(
        p,
        width=0.50,
        thickness=0.31,
        num_params=1,
        symmetry=True,
        num_modes=1,
        length=0.7,
        mesh_z=3,
    )
    return (
        Optimization(
            EME(),
            [Waveguide(p, 0.50, 0.31, 0.15), shape, Waveguide(p, 0.50, 0.31, 0.12)],
            mesh_z=10,
        ),
        shape,
    )


def test_geometry_grid_and_thickness():
    o, shape = setup_device()
    assert Taper.from_region(shape) == Taper(0.50, 0.50, 0.7, 2)
    lead = o.eme.layers[0].mode_solver
    for layer in o.eme.layers:
        m = layer.mode_solver
        assert m.thickness == 0.31
        np.testing.assert_array_equal(m.x, lead.x)
        np.testing.assert_array_equal(m.y, lead.y)
        xx, yy = [0.5 * (z[1:] + z[:-1]) for z in (m.x, m.y)]
        np.testing.assert_allclose(m.epsfunc(xx, yy), lead.epsfunc(xx, yy), atol=1e-11)


def test_public_shape_path():
    o, shape = setup_device()
    p = [0.31, 0.33]
    val, g, mon = o.optimize(p, dp=1e-5)
    assert mon.axes == "xyz" and abs(g[0]) > 1e-4
    assert o.get_design() == p
    np.testing.assert_allclose(val, o.eme.network_gradient().value)
    check, idx, value, monitor = o.calculate_fd_gradient(idx=[0], dp=5e-6)
    np.testing.assert_allclose(check[0], g[0], rtol=2e-4)
    assert idx == [0] and value == pytest.approx(val)
    assert monitor.axes == "xy" and o.get_design() == p
    _, _, _, _, _, monitor = o.forward_run()
    np.testing.assert_allclose(o.objective_gradient(monitor)[1], val, atol=1e-9)
    with pytest.raises(NotImplementedError):
        o.compute_final_gradient(None, None, None)


def test_restore_on_failure(monkeypatch):
    o, _ = setup_device()
    center = o.get_design()

    def fail(*args):
        raise RuntimeError("mode solve failed")

    monkeypatch.setattr(o.eme, "s_parameters", fail)
    with pytest.raises(RuntimeError):
        o.optimize([0.29, 0.34])
    assert o.get_design() == center


def test_slice_area_equals_rasterized_region():
    params = EMpyGeometryParameters(x=np.linspace(-1, 1, 31) ** 3)
    region = DynamicRect2D(
        params,
        input_width=0.5,
        output_width=0.76,
        length=2.0,
        mesh_z=8,
        num_params=3,
        symmetry=True,
        num_modes=1,
    )
    region.set_design(x.tolist())
    profile = region.get_n(region.grid_x, None, region.grid_z)
    fraction = (profile - SiO2(1.55)) / (Si(1.55) - SiO2(1.55))
    t = Taper.from_region(region)
    expected = t.sample(x)[0][1:-1]
    np.testing.assert_allclose(np.diff(region.grid_x) @ fraction, expected, atol=1e-12)


def test_alternate_channel_and_bad_trials():
    m = Strip((5, 4))
    t = Taper(0.50, 0.76, 2.0, 4)
    history = t.maximize(m, x, steps=1, source=0, target=0, step=1.0, backtracks=12)
    assert len(history) == 2 and history[-1][1] > history[0][1]
    for point, val in history:
        assert m.solve(*t.sample(point)[:2]).reflection == pytest.approx(val)
    with pytest.raises(ValueError):
        t.maximize(m, x, steps=0.5)
    assert Optimization(EME()).get_design_readable() == ([], [])
