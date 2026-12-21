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


def test_lumerical_rib():
    eme=EME([Layer(guide(w,2,.2),2,1.,length) for w,length in [(.8,2.),(1.,1.)]])
    s = eme.s_parameters()[0]
    np.testing.assert_allclose(abs(s[2:,:2].diagonal()), [.988224,.986166], atol=.005,rtol=0)
    assert eme.flux_gain <= 1.001


def test_original_rib_buffer():
    eme=EME([Layer(guide(w,3,.1),3,1.,length) for w,length in [(.8,2.),(1.,1.)]],
            mode_buffer=5,require_partner=True)
    assert eme.s_parameters().shape == (1,6,6)
    assert eme.flux_gain <= 1.001 and eme.propagation_gain <= 1+1e-10
    assert eme.diagnostics[0]["flux_gain"] <= 1.001
    assert (2,3) in eme.diagnostics[0]["matches"]
