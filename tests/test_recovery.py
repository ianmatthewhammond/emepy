import numpy as np
import pytest
from emepy import Mode, get_epsfunc, interp2d
from emepy.optimization import Optimization

pytestmark = pytest.mark.fast


def test_interpolation_and_permittivity():
    x, y = np.arange(4.), np.arange(6.)
    f = x[:, None] + 2j * y
    np.testing.assert_array_equal(interp2d(x, y, x, y, f), f)
    np.testing.assert_allclose(interp2d(x + .1, y + .2, x, y, f)[:-1, :-1], (f + .1 + .4j)[:-1, :-1])
    eps = get_epsfunc(.5, .4, 4., 6., 3., 1., compute=True)
    assert eps(x, y)[2, 3] == 9 and eps(x, y)[0, 0] == 1


def test_recompute_magnitudes():
    m = Mode(np.arange(3), np.arange(6), Ex=np.ones((3, 6)), Hy=np.ones((3, 6)))
    m *= 2j
    np.testing.assert_allclose(m.H, 2)
    m.Ex[:] = 3
    np.testing.assert_allclose(m.E, 3)


class Region:
    gradient = Optimization.gradient

    def __init__(self):
        self.design = [1., 2.]
        self.calls = 0

    def get_design(self):
        return self.design

    def set_design(self, d):
        self.design = list(d)

    def get_n(self, *args):
        self.calls += 1
        if self.calls == 6:
            raise RuntimeError("test failure")
        x, y = self.design
        return np.sqrt(x + y**2)


@pytest.mark.parametrize("h", [1e-3, 1e-5, 1e-6])
def test_gradient(h):
    region = Region()
    grids = [np.arange(2)] * 3
    jac = region.gradient(*grids, dp=h)
    np.testing.assert_allclose(jac[0, 0, 0, 0, 0], [1., 4.], rtol=0, atol=1e-8)
    assert region.design == [1, 2]
    with pytest.raises(RuntimeError):
        region.gradient(*grids, dp=h)
    assert region.design == [1, 2]


@pytest.mark.parametrize("smooth", [True, False])
def test_rectangle_placement_and_sampling(smooth):
    from emepy import MSEMpy, vertices_to_n
    x, y = np.linspace(-1, 1, 19)**3, np.linspace(-1, 1, 11)
    guide = MSEMpy(width=.44, thickness=.33, center=(.4, .2), x=x, y=y, subpixel=smooth,
                   core_index=3., cladding_index=1.)
    np.testing.assert_array_equal(guide.x, x)
    np.testing.assert_array_equal(guide.y, y)
    a, b = (x[1:]+x[:-1])/2, (y[1:]+y[:-1])/2
    if smooth:
        expected = vertices_to_n([(.18, .035), (.62, .035), (.62, .365), (.18, .365)], x, y, True, 3., 1.)
    else:
        expected = np.where((abs(a[:, None]-.4) <= .22) & (abs(b-.2) <= .165), 3., 1.)
    np.testing.assert_allclose(guide.epsfunc(a, b), expected**2, atol=1e-12, rtol=0)


def test_public_imports():
    import emepy
    assert all(getattr(emepy, name) is not None for name in emepy.__all__)


def test_magnetic_reconstruction_without_ann_weights():
    from emepy.reconstruction import compute_other_fields
    x,y = np.linspace(0,2.5,16), np.linspace(0,2.5,18)
    f = np.sin(np.pi*x[:,None]/2.5)*np.sin(np.pi*y/2.5)
    m = Mode(x=x,y=y,wl=1.55,neff=2.,Hx=0j*f,Hy=f+0j)
    eps = lambda a,b: np.full((len(a),len(b)),4.)
    compute_other_fields(m,eps,eps)
    m.normalize()
    np.testing.assert_allclose(m.x,-m.x[::-1],atol=1e-14)
    assert m.inner_product(m).real == pytest.approx(1)
    assert all(a.shape==(16,18) and np.all(np.isfinite(a)) for a in m.get_fields())
