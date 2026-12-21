import numpy as np
import pytest

from emepy.spectral import Strip, cascade, interface, modes
from emepy.network import through, star


def test_cancellation():
    m = Strip((6, 5))
    a, b = m.modes(0.46), m.modes(0.54)
    assert 1 < a.count < len(a.beta)
    assert (b.beta.imag > 0).any()
    np.testing.assert_allclose(cascade([a, b, a], [0.0]).s, through(a.count), atol=2e-12)
    near = cascade([a, b, a], [1e-6])
    assert abs(near.transmission - 1) < 1e-9


def test_maxwell_and_pec_spectrum():
    m = Strip((5, 4), core=1.8, clad=1.8)
    p, q = m.operators(0.4)
    a = m.modes(0.4)
    np.testing.assert_allclose(p @ a.h, a.e * a.beta, atol=2e-12)
    np.testing.assert_allclose(q @ a.e, a.h * a.beta, atol=2e-12)
    ax = 2 * np.pi * np.arange(5) / m.box[0]
    ay = 2 * np.pi * (np.arange(4) + 0.5) / m.box[1]
    theory = (2 * np.pi * 1.8 / 1.55) ** 2 - ax[:, None] ** 2 - ay[None, :] ** 2
    np.testing.assert_allclose(
        np.sort((a.beta**2).real), np.sort(np.r_[theory.ravel(), theory[1:].ravel()]), atol=1e-11
    )


def test_reciprocal_open_ports_and_reconstruction():
    m = Strip((6, 5))
    sol = m.solve([0.46, 0.6, 0.42, 0.65], [0.05, 0.27])
    s = sol.s
    np.testing.assert_allclose(s, s.T, atol=2e-12)
    np.testing.assert_allclose(s.conj().T @ s, np.eye(len(s)), atol=2e-12)
    a, b, c, d = sol.layers
    n = len(a.beta)
    raw = interface(a, b)
    for j, (layer, next_layer, length) in enumerate(zip((b, c), (c, d), sol.lengths)):
        phase = np.exp(1j * layer.beta * length)
        raw = star(star(raw, through(n) * np.tile(phase, 2), n), interface(layer, next_layer), n)
        fw, bw = sol.waves[j]
        for f, g in ((fw, phase[:, None] * bw), (phase[:, None] * fw, bw)):
            flux = np.real((layer.e @ (f + g)).conj().T @ (layer.h @ (f - g))).diagonal()
            np.testing.assert_allclose(
                flux,
                np.sum(abs(s[a.count :]) ** 2, axis=0) - np.r_[np.zeros(a.count), np.ones(d.count)],
                atol=1e-11,
            )
    keep = np.r_[: a.count, n : n + d.count]
    np.testing.assert_allclose(s, raw[np.ix_(keep, keep)], atol=1e-11)


def test_decay_and_cutoff():
    m = Strip((5, 4))
    r = m.solve([0.46, 0.54, 0.46], [5000.0])
    assert np.isfinite(r.s).all()
    with pytest.raises(ValueError, match="cutoff"):
        modes(np.eye(2), np.diag([1, 0]))
    for w, l in (([0.46, 0.55], [-1]), ([0.46, 0.55, 0.46], [-1]), ([0.46, 4.0], [])):
        with pytest.raises(ValueError):
            m.solve(w, l)


def test_windows_and_power():
    from emepy.spectral import _window

    x, w = 2.6, 0.46
    a = 2 * np.pi * np.arange(6) / x
    z, weights = np.polynomial.legendre.leggauss(64)
    for sine in (True, False):
        freq = a[1:] if sine else a
        trig = np.sin if sine else np.cos
        u = trig(freq[:, None] * z * w / 2) * np.sqrt(np.where(freq[:, None] == 0, 1, 2) / x)
        np.testing.assert_allclose(
            _window(freq, x, w, sine), (u * weights) @ u.T * w / 2, atol=1e-14
        )
    for clad in [1.444, 3.4757]:
        model = Strip((6, 5), clad=clad)
        a = model.modes(w)
        n = a.count
        np.testing.assert_allclose(a.e[:, :n].T @ a.h[:, :n], np.eye(n), atol=1e-10)
        sol = cascade([a, a, a], [0.25])
        np.testing.assert_allclose(
            sol.s[n:, :n], np.diag(np.exp(1j * a.beta[:n] * 0.25)), atol=1e-12
        )
