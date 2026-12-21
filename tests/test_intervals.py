"""Asymmetric full-domain TE converter and geometry derivatives."""

import numpy as np
import pytest
from scipy.optimize import brentq
from emepy.element import Experiment, Mesh
from emepy.intervals import IntervalTE, _pairs
from emepy.spectral import cascade, _integrals

pytestmark = pytest.mark.fast

BASE = ((-0.3, -0.1, 0.0, 0.1), (-0.4, -0.1, 0.0, 0.1), (-0.3, 0.1), (-0.3, 0.0))
LENS = (0.15,) * 4


def test_baseline_refinement_and_analytic_lead():
    def slab(k, core, clad, width, mode):
        v = k * width / 2 * np.sqrt(core**2 - clad**2)
        u = brentq(lambda z: z - mode * np.pi / 2 - np.arccos(z / v), mode * np.pi / 2, v)
        return np.sqrt((core * k) ** 2 - (2 * u / width) ** 2)

    results = []
    for n in [10, 16, 20]:
        m = IntervalTE(mesh=Mesh(n, cells=max(4, n // 4)))
        result = m.evaluate(BASE, LENS)
        results.append(result["T"])
        assert result["ports"] == (2, 3)
        assert result["gain"] < 1.001
        assert result["reciprocity"] < 1e-10
        sol = m.solve(BASE, LENS)
        check = cascade(sol.layers, LENS)
        np.testing.assert_allclose(sol.s, check.s, atol=1e-11)
        assert result["T"] == pytest.approx(abs(check.s[3, 0]) ** 2)
        assert result["T0"] == pytest.approx(abs(check.s[2, 0]) ** 2)
        assert result["R"] == pytest.approx(abs(check.s[0, 0]) ** 2)
    assert abs(results[-1] - results[-2]) < 5e-4
    assert results[-1] == pytest.approx(0.6068441, abs=2e-6)
    k = 2 * np.pi / m.spec.wavelength
    for index, width, layer in [(0, 0.30, sol.layers[0]), (1, 0.58, sol.layers[-1])]:
        beta = slab(k, m.spec.core, m.spec.clad, width, index)
        assert abs(layer.beta[index] - beta) / k < 3e-4


def test_all_endpoints_and_lengths():
    m = IntervalTE(mesh=Mesh(8))
    rows = ((-0.38, -0.11, 0.013, 0.17), (-0.23, 0.21))
    point = np.r_[rows[0], rows[1], 0.132, 0.224]

    def val(x):
        sol = m.solve((x[:4], x[4:6]), x[6:])
        s = cascade(sol.layers, sol.lengths).s
        return abs(s[sol.layers[0].count + 1, 0]) ** 2

    predicted = m.evaluate(rows, point[6:])["gradient"]
    h = 2e-6
    actual = [(val(point + d) - val(point - d)) / (2 * h) for d in h * np.eye(len(point))]
    np.testing.assert_allclose(predicted, actual, rtol=2e-6, atol=1e-8)


def test_parity_and_mirror_gradient():
    # Odd physical element count tests the central element straddling x=0.
    m = IntervalTE(mesh=Mesh(9))
    assert m.evaluate([(-0.2, 0.2), (-0.25, -0.11, 0.11, 0.25)], [0.1, 0.2])["T"] < 1e-18
    x = np.array([-0.27, -0.14, 0.01, 0.23])
    a, b = (m.evaluate([r], [0.19]) for r in (x, -x[::-1]))
    assert a["T"] > 1e-5
    np.testing.assert_allclose(a["T"], b["T"], atol=1e-10)
    np.testing.assert_allclose(a["gradient"][:4], -b["gradient"][-2::-1], atol=1e-9)
    np.testing.assert_allclose(a["gradient"][-1], b["gradient"][-1], atol=1e-9)


def test_merge_split_and_empty_rows():
    m = IntervalTE(mesh=Mesh(8))
    r = (-0.22, 0.17)
    one = m.evaluate([r], [0.27])
    two = m.evaluate([r, r], [0.18, 0.09])
    np.testing.assert_allclose(one["T"], two["T"], atol=1e-12)
    np.testing.assert_allclose(
        one["gradient"][:2], two["gradient"][:4].reshape(2, 2).sum(axis=0), atol=1e-9
    )
    np.testing.assert_allclose(one["gradient"][-1], two["gradient"][-2:], atol=1e-9)
    no_gap = m.evaluate([r, ()], [0.27, 0.0])
    np.testing.assert_allclose(one["T"], no_gap["T"], atol=1e-12)
    baseline = m.solve([r], [0.27])
    baseline.layers[1].e[:] = np.nan
    np.testing.assert_allclose(m.evaluate([r], [0.27])["T"], one["T"], atol=1e-12)


def test_wall_on_element_boundary():
    m = IntervalTE(mesh=Mesh(8))
    r = np.array([-0.25, 0.185])
    profile = lambda x: m.evaluate([x], [0.23])
    for i in [0, 1]:
        h = 1.0e-6
        d = h * np.eye(2)[i]
        fd = (profile(r + d)["T"] - profile(r - d)["T"]) / (2 * h)
        assert profile(r)["gradient"][i] == pytest.approx(fd, abs=2.0e-6)


@pytest.mark.parametrize("dz", [0.0, 0.15, 2.0])
def test_pair_integrals(dz):
    roots = np.array([12.0, 12.0 + 1.0e-13, 11.5, 3 + 2j, 1200j], complex)
    for fast, ref in zip(_pairs(roots, dz)[:2], _integrals(roots, dz)):
        np.testing.assert_allclose(fast, ref, atol=1e-12)


@pytest.mark.parametrize(
    "rows,lengths",
    [
        (((-0.2,),), [0.1]),
        (((-0.2, 0.1, 0.05, 0.2),), [0.1]),
        (((-0.2, 0.1),), [-0.1]),
        (((-0.2, 1.1),), [0.1]),
        (((np.nan, 0.1),), [0.1]),
        (((-0.2, 0.1),), []),
        (((0j, 0.1),), [0.1]),
        (((-0.2, 0.1),), [0.1j]),
    ],
)
def test_invalid_design(rows, lengths):
    with pytest.raises(ValueError):
        IntervalTE(mesh=Mesh(8)).evaluate(rows, lengths)


def test_missing_odd_mode():
    with pytest.raises(ValueError, match="TE1"):
        IntervalTE(Experiment(right=0.16), Mesh(8))
