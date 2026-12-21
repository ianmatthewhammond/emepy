import numpy as np
import pytest
from emepy import EME, Layer, Mode
from emepy.geometries import DynamicRect2D, EMpyGeometryParameters, Waveguide
from emepy.optimization import Optimization
from test_junction import Fixed, wave

pytestmark = pytest.mark.fast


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


def test_monitor_nonorthogonal_readout():
    first = wave()
    second = wave(pol=1)
    second.Ex += 0.15 * first.Ex
    second.Hy += 0.15 * first.Hy
    layer = Layer(Fixed(first, second), 2, 1.0, 0.33)
    o = Optimization(EME())
    e = o.eme
    e.add_layer(layer)
    monitor = e.add_monitor(axes="xy", location=0.33)
    e.propagate(left_coeffs=[0.4 - 0.25j, 0.32 + 0.7j], right_coeffs=[0.5, 0.3j])
    amplitude, power = o.objective_gradient(monitor)
    expected = (0.4 - 0.25j) * np.exp(2j * np.pi * 0.33)
    np.testing.assert_allclose(amplitude, expected, atol=1e-12)
    np.testing.assert_allclose(power, abs(expected) ** 2, atol=1e-12)


def test_gradient_step_improves_a_real_taper():
    """The original gradient could point the wrong way."""
    params = EMpyGeometryParameters(mesh=40, cladding_width=2.0, cladding_thickness=1.4)
    taper = DynamicRect2D(params, width=.5, thickness=.22, length=1., num_params=2, symmetry=True,
                          mesh_z=5, input_width=.45, output_width=.8)
    ends = [Waveguide(params, w, .22, .1) for w in (.45, .8)]
    device = Optimization(EME(quiet=True, tolerance=None, method="admittance"), [ends[0], taper, ends[1]], mesh_z=5)
    start = np.array(device.get_design())
    value, gradient, _ = device.optimize(start, dp=1e-3)
    widths = np.zeros_like(gradient)
    widths[::2] = gradient[::2]
    better, _, _ = device.optimize(start + .01 * widths / np.linalg.norm(widths), dp=1e-3)
    assert better - value == pytest.approx(.01 * np.linalg.norm(widths), rel=.35)
    with pytest.raises(NotImplementedError):
        device.compute_final_gradient(None, None, None)
