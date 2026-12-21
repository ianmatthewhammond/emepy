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
