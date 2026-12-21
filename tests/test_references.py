"""Scalar observations from Floris Laporte's issue #12 second notebook.
https://github.com/BYUCamachoLab/emepy/issues/12
The external files are not bundled. Only magnitudes at the aligned ports
are comparable because the reference phase convention is unspecified.
"""
import numpy as np
import pytest
from emepy import EME, Layer, MSEMpy, vertices_to_n

pytestmark = pytest.mark.reference


def guide(w,count,slab):
    x,y = np.linspace(-1.5,1.5,101),np.linspace(-.5,2,101)
    xc,yc = (x[1:]+x[:-1])/2,(y[1:]+y[:-1])/2
    u=w/2
    n = vertices_to_n([(-1.5,0),(-1.5,slab),(-u,slab),(-u,1.5),(u,1.5),
                       (u,slab),(1.5,slab),(1.5,0)],x,y,False,3.4,1.4)
    clad = ((yc <= slab+.2) | (abs(xc[:,None]) <= u+.1)) & (yc <= 1.7)
    n[~clad] = 1.
    return MSEMpy(1., x=x[:-1], y=y[:-1], n=n, num_modes=count,subpixel=False)


LUMERICAL = np.array([.988224, .986166])


def rib(method):
    layers = [Layer(guide(w, 2, .2), 2, 1., length) for w, length in [(.8, 2.), (1., 1.)]]
    return EME(layers, method=method, tolerance=None)


def test_lumerical_rib():
    """The absorbing closure matches a single abrupt step. The two closures bracket it."""
    absorbing, keeping = [abs(rib(m).s_parameters()[0][2:, :2].diagonal()) for m in ("admittance", "dual")]
    np.testing.assert_allclose(absorbing, LUMERICAL, atol=.005, rtol=0)
    assert np.all((absorbing - 5e-4 < LUMERICAL) & (LUMERICAL < keeping))


def test_missing_mode_warning():
    eme = rib("dual")
    eme.tolerance = .01
    with pytest.warns(RuntimeWarning, match="retained modes"):
        eme.propagate()
    assert .01 < eme.power_uncertainty < .05


@pytest.mark.parametrize("method", ["dual", "admittance"])
@pytest.mark.parametrize("count", [2, 3, 4, 6])
def test_issue_12_has_no_gain(method, count):
    """The original solver returned elements above 36,000 for three modes."""
    layers = [Layer(guide(w, count, .1), count, 1., length) for w, length in [(.8, 2.), (1., 1.)]]
    eme = EME(layers, method=method, tolerance=None)
    s = eme.s_parameters()[0]
    assert abs(s).max() < 1.001
    assert eme.propagation_gain <= 1 + 1e-10


def test_original_rib_buffer():
    layers = [Layer(guide(w, 3, .1), 3, 1., length) for w, length in [(.8, 2.), (1., 1.)]]
    eme = EME(layers, method="admittance", mode_buffer=5, require_partner=True, tolerance=None)
    assert eme.s_parameters().shape == (1, 6, 6)
    assert eme.flux_gain <= 1.001 and eme.propagation_gain <= 1 + 1e-10
    assert eme.diagnostics[0]["flux_gain"] <= 1.001
    assert (2, 3) in eme.diagnostics[0]["matches"]


def strip(width, length):
    solver = MSEMpy(1.55, width, .22, mesh=60, cladding_width=2.4, cladding_thickness=1.8,
                    core_index=3.48, cladding_index=1.44)
    return Layer(solver, 1, 1.55, length)


@pytest.mark.parametrize("widths, lengths, reference", [
    ([.46, .54, .46], [0, .159, 0], .9964),
    ([.5, *(.525 + .05*np.arange(10)), 1.], [0, *[.2]*10, 0], .9981),
])
def test_default_on_gradual_devices(widths, lengths, reference):
    """References are the mean of two full-vector mode matching solvers, 0.0006 apart at most."""
    layers = [strip(w, l) for w, l in zip(widths, lengths)]
    default, absorbing = [
        abs(EME(layers, tolerance=None, **kw).s_parameters()[0, 1, 0])**2 for kw in ({}, {"method": "admittance"})
    ]
    assert default == pytest.approx(reference, abs=.005)
    assert absorbing < reference - .03
