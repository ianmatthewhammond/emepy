import numpy as np
import pytest
from emepy.adjoint import network_gradient
from emepy.spectral import Strip, sensitivity, cascade, modes, Modes
from emepy import EME, Layer
from .test_topology import cell, global_s
from .test_junction import Fixed, wave

pytestmark = pytest.mark.fast


@pytest.mark.parametrize("periods", [1, 2, 7, 50])
def test_periodic_unequal_and_local(periods):
    e = EME(cell(True), num_periods=periods)
    g = network_gradient(e, source=1, target=0)
    d = 1e-7

    def value(j, delta):
        layers = cell(True)
        layers[j].length += delta
        return abs(EME(layers, periods).s_parameters()[0, 0, 1]) ** 2

    for j, grad in enumerate(g.lengths):
        np.testing.assert_allclose(
            grad, (value(j, d) - value(j, -d)) / (2 * d), atol=4e-7, rtol=1e-6
        )
    if periods > 7:
        return
    rng = np.random.default_rng(19)
    parts = e.parts.copy()
    bars = g.parts.copy()
    if periods > 1:
        parts.append(e.return_join)
        bars.append(g.return_join)
    changes = [rng.normal(size=s.shape) + 1j * rng.normal(size=s.shape) for s in bars]

    def perturbed(delta):
        try:
            for p, m in zip(parts, changes):
                p.s_params[0] += delta * m
            return abs(global_s(parts * (periods - 1) + e.parts)[0][0, 1]) ** 2
        finally:
            for p, m in zip(parts, changes):
                p.s_params[0] -= delta * m

    predicted = sum(np.sum(b * m).real for b, m in zip(bars, changes))
    np.testing.assert_allclose(predicted, (perturbed(d) - perturbed(-d)) / (2 * d), atol=2e-7)


def test_buffered():
    def device(length):
        aux = wave(pol=1)
        aux.neff = 1.2
        layers = [
            Layer(Fixed(wave(z), aux), 1, 1.0, l) for z, l in [(1, 0.15), (2, length), (1, 0.19)]
        ]
        return EME(layers, 3, mode_buffer=1)

    g = network_gradient(device(0.2))
    val = lambda x: abs(device(x).s_parameters()[0, 1, 0]) ** 2
    assert abs(g.lengths[1]) > 1e-3
    np.testing.assert_allclose(g.lengths[1], (val(0.200001) - val(0.199999)) / 2e-6, rtol=1e-7)


@pytest.mark.parametrize("ports", [(0, None), (0, 0), (1, 3)])
def test_width_and_length(ports):
    m = Strip((6, 5))
    w = np.array([0.46, 0.54, 0.62, 0.51])
    l = np.array([0.09, 0.23])
    g = sensitivity(m, w, l, source=ports[0], target=ports[1])

    def val(w, l):
        sol = m.solve(w, l)
        return sol.transmission if ports[1] is None else abs(sol.s[ports[1], ports[0]]) ** 2

    for i, z in enumerate(1e-6 * np.eye(2)):
        d = np.pad(z, 1)
        np.testing.assert_allclose(g.widths[i], (val(w + d, l) - val(w - d, l)) / 2e-6, atol=1e-8)
        np.testing.assert_allclose(g.lengths[i], (val(w, l + z) - val(w, l - z)) / 2e-6, atol=1e-8)


def test_rotated_degenerate_subspace():
    # Repeated interior beta splits under perturbation, leads are nondegenerate.
    class Model:
        def __init__(self, angle):
            self.angle = angle

        def operators(self, w, derivative=False):
            d = np.array([[0.4, 0.2], [0.2, 0.6]])
            return (0 * d, d) if derivative else (np.eye(2), 2 * np.eye(2) + w * d)

        def solve(self, widths, lengths):
            mid = modes(*self.operators(widths[1]))
            if widths[1] == 0:
                c, s = np.cos(self.angle), np.sin(self.angle)
                r = np.array([[c, s], [-s, c]])
                mid = Modes(mid.beta, mid.e @ r, mid.h @ r)
            lead = modes(np.eye(2), np.array([[4.0, 0.4], [0.4, 1.0]]))
            return cascade([lead, mid, lead], lengths)

    model = Model(0.3)
    val = lambda w: model.solve([1, w, 1], [0.76]).transmission
    fd = (val(1e-5) - val(-1e-5)) / 2e-5
    assert abs(fd) > 1e-3
    for a in (0, 0.3, 1.3):
        np.testing.assert_allclose(sensitivity(Model(a), [1, 0, 1], [0.76]).widths, [fd], atol=1e-9)


def test_zero_length_and_deep_evanescent_decay():
    model = Strip((5, 4))
    w = [0.46, 0.6, 0.46]
    zero = sensitivity(model, w, [0.0])
    assert zero.widths[0] == pytest.approx(0.0, abs=1e-12)
    assert zero.lengths[0] == pytest.approx(0.0, abs=1e-12)
    long = sensitivity(model, w, [500.0])
    assert np.isfinite([long.widths, long.lengths]).all()
    fd = (
        model.solve(w, [500.00001]).transmission - model.solve(w, [499.99999]).transmission
    ) / 2e-5
    np.testing.assert_allclose(long.lengths, fd, atol=1e-7)
