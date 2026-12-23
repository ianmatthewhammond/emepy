"""Full-vector open EME tests. Units are micrometers."""

from dataclasses import replace
import numpy as np
import pytest
from emepy import Block, CrossSection
from emepy.periodic import scatter
from emepy.spectral import Strip, cascade, sensitivity
from emepy.vector import PixelSection, Rectangle, Vector

pytestmark = pytest.mark.fast


def general():
    return Vector((5, 4), (1.6, 1.4), padding=0.3, symmetry=False)


def test_pec_limit_and_stretch():
    # The same subspace as Strip, with a different basis sign convention.
    m = Vector((6, 5), (1.6, 1.4), padding=0, stretch=0)
    ref = Strip(m.order, m.box)
    for model in (m, ref):
        p, q = model.operators(0.46)
        np.testing.assert_allclose(p, p.T, atol=1e-12)
        np.testing.assert_allclose(q, q.T, atol=1e-12)
    widths, lengths = [0.46, 0.54, 0.46], [0.159]
    np.testing.assert_allclose(
        m.solve(widths, lengths).transmission, ref.solve(widths, lengths).transmission, atol=1e-11
    )
    np.testing.assert_allclose(m.modes(0.46).beta[0], ref.modes(0.46).beta[0], atol=1e-11)
    opened = replace(m, padding=0.4, stretch=0.8)
    modes = opened.modes(0.46)
    assert modes.count == 1
    assert np.any((modes.beta.real > 0) & (modes.beta.imag > 0.1))
    assert np.min(modes.beta.imag[modes.count :]) >= 0
    p, q = opened.operators(0.46)
    np.testing.assert_allclose(p @ modes.h, modes.e * modes.raw_beta, atol=1e-10)
    np.testing.assert_allclose(q @ modes.e, modes.h * modes.raw_beta, atol=1e-10)


def test_disappearing_general_section():
    m = general()
    widths = [0.46, Rectangle(0.4, 0.2, x=0.1, y=-0.12), 0.46]
    s = m.solve(widths, [0]).s
    eye = np.eye(len(s) // 2)
    np.testing.assert_allclose(s, np.block([[0 * eye, eye], [eye, 0 * eye]]), atol=2e-10)
    # Even a homogeneous interior that has no guided mode still connects.
    air = m.solve([0.46, (), 0.46], [0.01])
    assert air.layers[1].count == 0
    assert np.isfinite(air.s).all()


def test_geometry_vjp():
    model = general()
    r = Rectangle(0.54, 0.22, 0.08, -0.06)
    lens = np.array([0.2, 0.23])
    w = [0.46, r, 0.44, 0.54]
    s = model.solve(w, lens).s
    np.testing.assert_allclose(s, s.T, atol=2e-10)
    rng = np.random.default_rng(772)
    seed = rng.normal(size=s.shape) + 1j * rng.normal(size=s.shape)

    def objective(section, l):
        return np.sum(seed * model.solve([0.46, section, 0.44, 0.54], l).s).real

    coords = ["width", "height", "x", "y"]
    g, gl = model.geometry_vjp(w, lens, seed, [(0, 0, c) for c in coords])
    h = 1e-6
    for i, c in enumerate(coords):

        def val(d):
            return objective(replace(r, **{c: getattr(r, c) + d}), lens)

        np.testing.assert_allclose(g[i], (val(h) - val(-h)) / (2 * h), atol=1e-7)
    for i, d in enumerate(h * np.eye(2)):
        np.testing.assert_allclose(
            gl[i], (objective(r, lens + d) - objective(r, lens - d)) / (2 * h), atol=1e-7
        )


def test_pair_and_mixed_materials():
    m = general()
    r = Rectangle(0.18, 0.205, -0.18, 0, index=2.95)
    s = Rectangle(0.205, 0.21, 0.2, 0)
    fp = m.operators((r, s), derivative=(1, "x"))
    h = 1e-6
    plus = m.operators((r, replace(s, x=s.x + h)))
    minus = m.operators((r, replace(s, x=s.x - h)))
    np.testing.assert_allclose(fp, (np.asarray(plus) - minus) / (2 * h), atol=1e-7)
    # Normal averaging is exact for the matching tessellation.
    rc = replace(r, height=0.21)
    px = PixelSection(
        [-0.27, -0.09, 0.0975, 0.3025], [-0.105, 0.105], [[2.95**2], [m.clad**2], [m.core**2]]
    )
    np.testing.assert_allclose(m.operators((rc, s)), m.operators(px), atol=2e-12)
    with pytest.raises(ValueError, match="Tied moving walls"):
        m.operators((rc, s), derivative=(1, "height"))


def test_pixel_gradients():
    m = general()
    rng = np.random.default_rng(7568)
    x = [-0.24, -0.09, 0, 0.24]
    y = [-0.17, -0.10, 0.11]
    a = rng.uniform(2, 11, (3, 2))
    dp = rng.normal(size=a.shape)
    sections = lambda h: [0.46, PixelSection(x, y, a + h * dp), 0.54]
    seg = [0.18]
    sol = m.solve(sections(0), seg)
    seed = rng.normal(size=sol.s.shape) + 1j * rng.normal(size=sol.s.shape)
    g, l = m.pixel_vjp(sections(0), seg, seed)
    val = lambda h: np.real(np.sum(seed * m.solve(sections(h), seg).s))
    np.testing.assert_allclose(
        np.sum(g[0] * dp), (val(1.0e-5) - val(-1.0e-5)) / 2.0e-5, atol=1.0e-7
    )


def test_consistency_and_cluster():
    m = Vector((6, 5), (1.6, 1.4))
    widths = [0.46, 0.54, 0.46]
    lengths = [0.159]
    sol = m.solve(widths, lengths)
    seed = np.zeros_like(sol.s)
    seed[1, 0] = 2 * sol.s[1, 0].conjugate()
    g, l = m.vjp(widths, lengths, seed)
    analytic = sensitivity(m, widths, lengths)
    np.testing.assert_allclose(g, analytic.widths, atol=1e-12)
    np.testing.assert_allclose(l, analytic.lengths, atol=1e-12)
    # A square guide in a square box has polarization degeneracy.
    basis = Vector((6, 6), (1.6, 1.6), padding=0.3, symmetry=False).modes(Rectangle(0.46, 0.46))
    assert abs(basis.beta[0] - basis.beta[1]) < 1e-9
    n = basis.count
    np.testing.assert_allclose(basis.e[:, :n].T @ basis.h[:, :n], np.eye(n), atol=1e-10)


def test_periodic_and_gain_warning():
    m = Vector((6, 5), (1.6, 1.4), lossless=False)
    a, b = 0.46, 0.54
    # Compare complex S with explicit incidence and no doubling.
    widths = [a] + [a, b] * 3 + [b]
    lengths = [0.009, 0.01] * 3
    np.testing.assert_allclose(
        m.periodic(a, b, *lengths[:2], 3), m.solve(widths, lengths).s, atol=1.0e-11
    )
    with pytest.warns(RuntimeWarning, match="gain"):
        result = m.periodic(a, b, 0.159, 0.159, 50)
    assert abs(result[1, 0]) > 1
    with pytest.raises(ArithmeticError, match="gain"):
        replace(m, strict=True).periodic(a, b, 0.159, 0.159, 50)


def test_reject_invalid():
    with pytest.raises(ValueError):
        Vector(padding=0)
    with pytest.raises(ValueError):
        Vector(order=(1, 4))
    m = general()
    with pytest.raises(ValueError):
        m.modes(Rectangle(-1, 0.2))
    with pytest.raises(ValueError):
        m.modes((Rectangle(0.33, 0.15), Rectangle(0.24, 0.3)))
    with pytest.raises(ValueError):
        m.solve([(), 0.5], [])
    with pytest.raises(ValueError):
        m.periodic(0.45, 0.55, 0.15, -0.01, 3)
    with pytest.raises(ValueError):
        PixelSection([1, 0], [1, 2], [[2.0]])
    with pytest.raises(ValueError):
        PixelSection([0, 1], [1, 2], [[-2.0]])
    with pytest.raises(ValueError):
        Vector().modes(Rectangle(0.33, 0.2, x=0.01))


def test_guided_power_and_polarization():
    m = Vector((7, 6), (1.6, 1.4), padding=0.3, symmetry=False)
    s = m.solve([0.46, 0.54, 0.46], [0.159])
    report = m.power_report(s)
    assert report["ex_fraction"][0] > 0.95 and report["ex_fraction"][1] < 0.05
    # Centering preserves orthogonal polarizations.
    np.testing.assert_allclose(s.s[1::2, 0::2], 0.0, atol=1e-10)
    np.testing.assert_allclose(report["channel_power"][2, 0], s.transmission)
    np.testing.assert_allclose(report["outgoing_fraction"][0], s.transmission + s.reflection)
    np.testing.assert_allclose(report["gram"], report["gram"].conj().T)
    assert report["reciprocity_error"] < 1e-10
    with pytest.raises(ValueError):
        replace(m, stretch=2.0).power_report(s)


def test_closed_reference_flux():
    m = Vector((5, 4), (1.6, 1.4), padding=0, stretch=0)
    s = m.solve([0.46, 0.54, 0.46], [0.159])
    report = m.power_report(s)
    np.testing.assert_allclose(report["gram"], np.eye(len(s.s)), atol=1e-10)
    np.testing.assert_allclose(
        report["net_outward_fraction"], report["outgoing_fraction"] - 1, atol=1e-10
    )
    np.testing.assert_allclose(report["aperture_gain"], report["coefficient_gain"], atol=1e-10)


def test_longitudinal_phase_and_symmetric_subspace():
    # Basis parity maps m=0,2,4,... and n=1,3,5,... of the full problem.
    p = dict(box=(1.6, 1.4), padding=0.3)
    even = Vector(order=(5, 4), **p)
    full = Vector(order=(8, 7), symmetry=False, **p)
    t = [0.46, 0.54, 0.46]
    l = [0.04]
    a = even.solve(t, l)
    b = full.solve(t, l)
    np.testing.assert_allclose(b.s[::2, ::2], a.s, atol=1e-10)


def test_guided_betas_partial():
    m = general()
    ref = m.modes(0.46)
    subset = m.guided_betas(0.46, count=2)
    np.testing.assert_allclose(subset, ref.beta[:2], rtol=1.0e-8, atol=1.0e-10)
    with pytest.raises(ValueError, match="count"):
        m.guided_betas(0.46, count=0)
    with pytest.raises(ValueError, match="enough guided"):
        m.guided_betas((), count=1)


def test_tied_wall_derivatives_differ():
    # The two finite-order factorizations on opposite sides differ because
    # the inverse of the combined window is nonlinear in its permittivity.
    m = general()
    a = Rectangle(0.18, 0.21, -0.18, 0, index=2.95)
    b = Rectangle(0.205, 0.21, 0.2, 0)

    def q(h):
        return m.operators((a, replace(b, height=b.height + h)))[1]

    for h in (1e-5, 1e-7):
        assert np.linalg.norm((q(h) + q(-h) - 2 * q(0)) / h) > 1e-3


def pair(center, width=.5):
    return CrossSection([Block((x - width / 2, x + width / 2), (-.11, .11), 3.4757) for x in (-center, center)], 1.444)


def test_junction_between_two_bases_of_one_guide():
    guide = CrossSection.strip(.5, core=3.48, clad=1.44)
    shared = dict(order=(20, 9), box=(1.5, 1.2), stretch=4., symmetry=(False, True), core=1.44, clad=1.44)
    a = Vector(walls=((-.25, .25), (-.11, .11)), **shared).modes(guide)
    b = Vector(walls=((-.35, -.25, .25, .35), (-.11, .11)), **shared).modes(guide)
    there, back = scatter([a, b], []).s, scatter([b, a], []).s
    assert abs(there[a.count, 0]) ** 2 == pytest.approx(1, abs=1e-4)
    assert abs(there[0, 0]) ** 2 < 1e-6
    np.testing.assert_allclose(there, there.T, atol=1e-12)
    np.testing.assert_allclose(abs(back[b.count, 0]), abs(there[0, a.count]), atol=1e-3)


def test_mirror_symmetries_are_solved_apart():
    model = Vector((14, 8), (3., 1.2), symmetry=False, stretch=4., core=1.444, clad=1.444)
    layers = [model.modes(pair(v)) for v in (.65, .6, .65)]
    assert len(set(layers[0].rows)) == 4
    np.testing.assert_allclose(scatter(layers, [.7]).s, cascade(layers, [.7]).s, atol=1e-11)
    # One section without the symmetry is enough to mix them.
    layers[1] = model.modes(CrossSection.strip(.6, x=.2, core=3.4757, clad=1.444))
    np.testing.assert_allclose(scatter(layers, [.7]).s, cascade(layers, [.7]).s, atol=1e-11)
