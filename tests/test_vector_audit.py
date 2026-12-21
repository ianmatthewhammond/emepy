"""Failure probes from the second interface audit."""

from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.linalg import block_diag

from emepy import spectral
from emepy.models import Model, ModelTools
from emepy.network import through
from emepy.scattering import junction, reference_admittance
from emepy.vector import Vector
from .test_junction import wave

pytestmark = pytest.mark.fast


def test_default_load_under_changes_of_basis():
    # The right side has a genuinely missing transverse profile. Identical
    # complete left/right trace spans would hide the dependence on the load.
    left = [wave(), wave(3.0, pol=1)]
    right = [wave(1.5)]
    right[0].Ex *= 0.5 + right[0].x[:, None]
    right[0].Hy *= 0.5 + right[0].x[:, None]
    right[0].normalize()
    s, d = junction(left, right, diagnostics=True)
    rng = np.random.default_rng(735)
    transforms = [np.diag([5.0, 0.5]), np.array([[1.0, 0.8j], [0.0, 0.6]])]
    transforms.extend(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(4))
    for t in transforms:
        rotated = [left[0] * x + left[1] * y for x, y in t.T]
        f, b = junction(rotated, right, diagnostics=True)
        change = block_diag(t, 1.0)
        np.testing.assert_allclose(change @ f, s @ change, atol=1e-11)
        np.testing.assert_allclose(f, junction(rotated, right), atol=1e-11)
        assert d["admittance"] == pytest.approx(b["admittance"])
        assert reference_admittance(rotated, right) == pytest.approx(d["admittance"])
        for load, other in zip(d["load_gram"], b["load_gram"]):
            np.testing.assert_allclose(other, change.conj().T @ load @ change, atol=2e-11)
    # Neither side of the identity uses an edited S.
    g = d["propagation_gram"]
    np.testing.assert_allclose(g - s.conj().T @ g @ s, d["load_gram"].sum(axis=0), atol=2e-12)
    assert d["load_balance_error"] < 1e-12
    assert np.min(np.linalg.eigvalsh(d["load_gram"])) > -1e-12
    assert d["load_gram"][1, 0, 0].real > 1e-3


def test_lossless_legacy_interference_meter():
    a, b = wave(), wave()
    b.Hy *= 1 + 0.03j
    s, d = junction([a], [b], diagnostics=True)
    m = np.diag([1.0, 1 + 0.03j])
    identity = np.eye(2)
    net = (s + identity).conj().T @ m @ (s - identity)
    net = (net + net.conj().T) / 2
    np.testing.assert_allclose(d["net_outward_fraction"], np.diag(net).real, atol=1e-12)
    assert d["worst_net_outward"] == pytest.approx(np.linalg.eigvalsh(net)[-1])
    assert d["worst_net_outward"] > 0.01
    assert d["flux_gain"] == pytest.approx(1.0)


def test_wavelength_mismatch():
    a, b = wave(), wave()
    b.wl = 1.51
    with pytest.raises(ValueError, match="wavelength"):
        junction([a], [b])
    at = lambda w: Model(through(1), 1, w)
    with pytest.raises(ValueError, match="wavelength"):
        ModelTools._prop_all(at(1.0), at(None), at(1.51))
    assert ModelTools._prop_all(at(None), at(1.0)).wavelength == 1.0


def test_known_trace_spaces_are_checked():
    for m in [spectral.Strip((5, 4)), Vector((5, 4))]:
        a = m.modes(0.46)
        for other in [replace(m, wavelength=1.52), replace(m, box=(2.0, 1.3))]:
            b = other.modes(0.53)
            with pytest.raises(ValueError, match="trace spaces"):
                spectral.interface(a, b)
            with pytest.raises(ValueError, match="trace spaces"):
                spectral.cascade([a, b], [])
        # Changing material is allowed within a common physical frame.
        spectral.interface(a, replace(m, core=3.3).modes(0.46))


def test_coupled_continuity_beats_separate_inverse():
    # Left electric trace matrix has a tiny singular value. The physical
    # two-sided matching problem remains well conditioned.
    u = np.array([[0.8, -0.6], [0.6, 0.8]])
    l = SimpleNamespace(e=u @ np.diag([1.0, 1e-13]) @ u.T, h=np.eye(2))
    r = SimpleNamespace(e=np.eye(2), h=np.eye(2))
    s = spectral.interface(l, r)
    a = np.block([[l.e, -r.e], [l.h, r.h]])
    b = np.block([[-l.e, r.e], [l.h, r.h]])
    assert np.linalg.cond(a) < 3.0
    np.testing.assert_allclose(a @ s, b, atol=1e-13)


def test_evanescent_only_barrier_and_leads(monkeypatch):
    gen = lambda q: spectral.modes(np.eye(1), np.array([[q]]))
    a = gen(1.0)
    gamma = 1.8
    b = gen(-(gamma**2))
    assert b.count == 0
    with pytest.raises(ValueError, match="leads"):
        spectral.cascade([b, a], [])
    count = []
    old = spectral.interface

    def match(l, r):
        count.append(1)
        return old(l, r)

    monkeypatch.setattr(spectral, "interface", match)
    length = 0.17
    result = spectral.cascade([a, b, a], [length])
    assert len(count) == 1
    exact = 1 / (1 + (0.5 * (gamma + 1 / gamma) * np.sinh(gamma * length)) ** 2)
    assert result.transmission == pytest.approx(exact, abs=1e-12)
    assert result.transmission + result.reflection == pytest.approx(1.0, abs=1e-12)


def test_strict_aperture_guard_in_periodic_and_explicit():
    m = Vector(order=(7, 6), box=(1.6, 1.4), padding=0.3, symmetry=False, stretch=0.5)
    with pytest.warns(RuntimeWarning, match="aperture flux"):
        s, d = m.periodic(0.46, 0.54, 0.0, 0.0, 1, return_report=True)
    with pytest.warns(RuntimeWarning, match="aperture flux"):
        direct = m.solve([0.46, 0.54], [])
    assert d["coefficient_gain"] < 1.0
    assert d["aperture_gain"] > 1.01
    np.testing.assert_allclose(s, direct.s, atol=1e-11)
    for key, value in m.power_report(direct).items():
        np.testing.assert_allclose(d[key], value, atol=1e-11)
    strict = replace(m, strict=True)
    with pytest.raises(ArithmeticError, match="aperture"):
        strict.periodic(0.46, 0.54, 0.0, 0.0, 1)
    with pytest.raises(ArithmeticError, match="aperture"):
        strict.solve([0.46, 0.54], [])


def test_rectangular_adapter_keeps_planes_and_original_network():
    from emepy import MSEMpy, EME, Layer

    vector = Vector((6, 5), box=(1.6, 1.4))
    dims = [(0.46, 0.13), (0.54, 0.159), (0.46, 0.21)]
    e = EME([Layer(MSEMpy(1.55, w, 0.22, mesh=24), 1, 1.55, l) for w, l in dims], quiet=True)
    before = e.s_parameters().copy()
    network = e.network
    sol = e.vector_solve(vector)
    direct = vector.solve([0.46, 0.46, 0.54, 0.46, 0.46], [0.13, 0.159, 0.21])
    np.testing.assert_allclose(sol.s, direct.s, atol=1e-11)
    assert e.network is network
    np.testing.assert_array_equal(e.s_parameters(), before)
    for bad in [replace(vector, wavelength=1.6), replace(vector, clad=1.44)]:
        with pytest.raises(ValueError):
            e.vector_solve(bad)
    e.layers[0].mode_solver.width = 0.56
    with pytest.raises(ValueError, match="nominal rectangle"):
        e.vector_solve(vector)


def test_adapter_preserves_offset_and_rejects_custom_material():
    from emepy import MSEMpy, EME, Layer
    from emepy.vector import Rectangle

    vector = Vector((5, 4), symmetry=False, box=(1.6, 1.4), padding=0.3)
    solver = MSEMpy(1.55, 0.46, 0.24, mesh=18, center=(0.05, -0.01), subpixel=False)
    e = EME([Layer(solver, 1, 1.55, 0.02)])
    with pytest.raises(ValueError, match="symmetry"):
        e.vector_solve(replace(vector, symmetry=True))
    sol = e.vector_solve(vector)
    ref = vector.solve([Rectangle(0.46, 0.24, 0.05, -0.01)] * 3, [0.02])
    np.testing.assert_allclose(sol.s, ref.s, atol=1e-11)
    e.num_periods = 2
    with pytest.raises(ValueError, match="single-period"):
        e.vector_solve(vector)
    custom = MSEMpy(1.55, 0.46, 0.22, mesh=18, epsfunc=lambda x, y: np.full((len(x), len(y)), 4.0))
    with pytest.raises(ValueError, match="nominal"):
        EME([Layer(custom, 1, 1.55, 0.0)]).vector_solve(vector)
