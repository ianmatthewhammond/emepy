import numpy as np
import pytest
from emepy.spectral import Strip, sensitivity
from emepy.providers import OperatorModel, mode_derivative

pytestmark = pytest.mark.fast


def test_isolated_field_and_beta():
    m = Strip((5, 4))
    w = 0.56
    d = mode_derivative(m, w)
    h = 1e-6
    a, b = m.modes(w + h), m.modes(w - h)
    v = lambda layer: np.vstack([layer.e, layer.h])[:, :1]
    np.testing.assert_allclose(d.tangent, (v(a) - v(b)) / (2 * h), atol=1e-7)
    np.testing.assert_allclose(d.reduced[0, 0], (a.beta[0] - b.beta[0]) / (2 * h), atol=1e-7)


def test_cluster_derivative_and_splitting():
    j = np.array([[1, 0.5, 0.6], [0.5, 2, 0.9], [0.6, 0.9, 1.0]])

    def op(w):
        return np.eye(3), np.diag([4.0, 4.0, 1.0]) + (w - 0.5) * j

    m = OperatorModel(op, lambda w: (0 * j, j))
    with pytest.raises(ValueError, match="whole cluster"):
        mode_derivative(m, 0.5)
    g = lambda w: mode_derivative(m, w, [0, 1])
    h = 1e-5
    a, b, c = g(0.5 + h), g(0.5), g(0.5 - h)
    np.testing.assert_allclose((a.projector - c.projector) / (2 * h), b.dprojector, atol=1e-8)
    split = np.sort(np.linalg.eigvals(b.reduced).real)
    np.testing.assert_allclose(split, np.linalg.eigvalsh(j[:2, :2]) / 4, atol=1e-12)

    def val(w):
        return m.solve([0.6, w, 0.65], [0.2]).transmission

    grad = sensitivity(m, [0.6, 0.5, 0.65], [0.2])
    np.testing.assert_allclose(grad.widths, (val(0.5 + h) - val(0.5 - h)) / (2 * h), atol=1e-8)


def test_reject_asymmetric():
    with pytest.raises(ValueError, match="symmetric"):
        OperatorModel(lambda w: (np.eye(2), np.tri(2)), None).modes(0.5)


def test_isolated_higher_projector():
    m = Strip((5, 4))

    def g(w):
        return mode_derivative(m, w, [1])

    h = 1e-5
    np.testing.assert_allclose(
        g(0.55).dprojector, (g(0.55 + h).projector - g(0.55 - h).projector) / (2 * h), atol=1e-6
    )
