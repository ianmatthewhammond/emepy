import pytest
import numpy as np
from emepy import Strip, Taper, Planar
from emepy.evolution import strip_model, evolution, taper_model
from emepy.spectral import cascade

pytestmark = pytest.mark.fast


@pytest.mark.parametrize("order", [(3, 2), (5, 4)])
def test_full_complex_and_limits(order):
    model = Strip(order)
    solve = strip_model(model, 0.46, 0.51, backend="numpy")
    for lengths in ([0.0, 0.0], [0.12, 0.4], [1e-6, 3.0]):
        expected = model.solve([0.46, 0.54, 0.62, 0.51], lengths)
        np.testing.assert_allclose(solve([0.54, 0.62], lengths), expected.s, atol=2e-9, rtol=0)
    with pytest.raises(ValueError):
        solve([0.54], [1e4])


def test_analytic_taper():
    m = Strip(order=(5, 4), box=(2.0, 1.6))
    shape = Taper(0.50, 0.76, 2.0, 4)
    x = np.array([0.285, 0.5, 0.360, 1.0, 0.330, 1.5])
    f = taper_model(m, shape, backend="numpy")
    for d in [x, x + np.arange(6) * 0.004]:
        expected = m.solve(*shape.sample(d)[:2])
        np.testing.assert_allclose(f(d), expected.s, atol=1e-9, rtol=0)


def test_planar_open_contour():
    m = Planar(12, cells=6)
    profiles = [np.where(abs(m.x) < w / 2, 11.0, 2.1) for w in [0.37, 0.57, 0.41]]
    sol = m.solve(profiles, [0.28])
    p = np.eye(len(m._lap)) * m.k
    q = m._lap / m.k + m.k * np.diag(np.pad(profiles[1], m.cells, constant_values=m.clad**2))
    e = evolution(sol.layers[0], sol.layers[-1])
    np.testing.assert_allclose(e([p], [q], [0.28]), sol.s, atol=2e-9)


def test_wrong_gradient_backend_blocked():
    from emepy import EME

    with pytest.raises(ValueError, match="KLU"):
        EME().to_sax(backend="klu")


def test_scaling_bound():
    from emepy.evolution import required_levels

    m = Strip((4, 3))
    p, q = m.operators(0.54)
    n = required_levels([p], [q], [0.6])
    with pytest.raises(ValueError, match="Increase levels"):
        strip_model(m, 0.46, 0.46, backend="numpy", levels=n - 1)([0.54], [0.6])
    s = strip_model(m, 0.46, 0.46, backend="numpy", levels=n)([0.54], [0.6])
    np.testing.assert_allclose(s, m.solve([0.46, 0.54, 0.46], [0.6]).s, rtol=0, atol=1e-9)
