"""Analytic junction tests independent of any FD backend."""
import numpy as np
import pytest
from scipy.integrate import trapezoid
from emepy import Mode, Layer, EME, ActivatedLayer, InterfaceMultiMode, InterfaceSingleMode
from emepy.scattering import junction, flux_gram, flux_gain

pytestmark = pytest.mark.fast
x, y = np.linspace(0., 1., 5), np.linspace(0., 1., 7)**2


def wave(z=1., phi=0., pol=0):
    f = np.full((5, 7), np.exp(1j * phi))
    a, b = (f, f*0) if pol == 0 else (f*0, f)
    return Mode(x=x, y=y, wl=1., neff=1., n=f*0+1, Ex=a*np.sqrt(z), Ey=b*np.sqrt(z),
                Hx=-b/np.sqrt(z), Hy=a/np.sqrt(z))


class Fixed:
    after_x, after_y = x, y

    def __init__(self, *modes):
        self.modes = modes

    def solve(self):
        return self

    def get_mode(self, i):
        return self.modes[i]


@pytest.mark.parametrize("phi", np.linspace(0, 2*np.pi, 19))
@pytest.mark.parametrize("z", [1., 2.])
def test_impedance_and_phase(z, phi):
    left, right = wave(), wave(z, phi)
    r, t = (z-1)/(z+1), 2*np.sqrt(z)/(z+1)
    expected = [[r, t*np.exp(1j*phi)], [t*np.exp(-1j*phi), -r]]
    eme = EME([Layer(Fixed(m), 1, 1., 0.) for m in [left, right]])
    np.testing.assert_allclose(eme.s_parameters()[0], expected, atol=1e-10, rtol=0)
    a, b = eme.activated_layers[0]
    for cls in (InterfaceSingleMode, InterfaceMultiMode):
        j = cls(a, b)
        np.testing.assert_allclose(j.s_parameters()[0], expected, atol=1e-10, rtol=0)
        assert j.diagnostics["reciprocity_error"] < 1e-10
    for method in ("projection", "least_squares", "dual", "balanced"):
        np.testing.assert_allclose(junction([left], [right], method=method), expected, atol=1e-10, rtol=0)


def test_signed_flux_and_grids():
    a, b = wave(), wave(phi=np.pi/3)
    assert a.inner_product(b) == pytest.approx(np.exp(-1j*np.pi/3))
    b.Hy *= -1
    assert b.inner_product(b) == pytest.approx(-1)
    with pytest.raises(ValueError):
        b.normalize()
    b.Hy *= 1j
    with pytest.raises(ValueError):
        b.normalize()
    b.x = b.x + .1
    with pytest.raises(ValueError):
        a.inner_product(b)
    with pytest.raises(ValueError):
        junction([a], [b])
    with pytest.raises(ValueError, match="Dependent"):
        junction([a, a], [a])


def test_degenerate_rotation_and_nonorthogonal_coordinates():
    modes = [wave(), wave(pol=1)]
    rng = np.random.default_rng(173)
    for _ in range(5):
        u, _ = np.linalg.qr(rng.normal(size=(2, 2)) + 1j*rng.normal(size=(2, 2)))
        for transform in (u, u[:, ::-1], u @ np.array([[1, .3j], [0, .8]])):
            rotated = [modes[0]*p + modes[1]*q for p, q in transform.T]
            s, d = junction(modes, rotated, diagnostics=True)
            zeros = np.zeros((2, 2))
            np.testing.assert_allclose(s, np.block([[zeros, transform], [np.linalg.inv(transform), zeros]]),
                                       atol=1e-10, rtol=0)
            assert d["flux_gain"] == pytest.approx(1.)
            assert d["reciprocity_error"] < 1e-10


def test_direct_sampled_reference():
    left = [wave(), wave(2., pol=1)]
    right = [wave(1.3)]
    right[0].Ex *= .5+x[:, None]
    right[0].Hy *= .5+x[:, None]
    for i in range(3):
        (left+right)[i].normalize()
    # Explicitly form the dense full-grid half-space operators (small mesh only).
    weights = np.outer(trapezoid(np.eye(5), x), trapezoid(np.eye(7), y))
    def half(modes):
        e = np.array([np.r_[m.Ex.ravel(), m.Ey.ravel()] for m in modes]).T
        h = np.array([np.r_[m.Hy.ravel(), -m.Hx.ravel()] for m in modes]).T
        w = np.sqrt(np.tile(weights.ravel(), 2))[:, None]
        e, h = w*e, w*h
        return h, h @ h.conj().T + 2*(np.eye(len(e))-e @ np.linalg.pinv(e))
    a, l = half(left)
    b, r = half(right)
    h = np.column_stack((a, b))
    ref = h.conj().T @ np.linalg.solve(l+r, 2*h)-np.eye(3)
    s, d = junction(left, right, method="admittance", admittance=2., diagnostics=True)
    np.testing.assert_allclose(s, ref, atol=1e-11, rtol=0)
    assert d["flux_gain"] <= 1 + 1e-12
    assert d["e_residual"][0] > .01
    assert d["h_residual"][0] > .01
