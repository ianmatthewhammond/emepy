import numpy as np
import pytest
from emepy import EME, Layer
from emepy.sweeps import sweep, wavelength_sweep
from .test_junction import Fixed, wave
from .test_topology import cell

pytestmark = pytest.mark.fast


def test_parameter_sweeps():
    e = EME(cell())
    reference = e.s_parameters()
    for p, s in zip([1,5],sweep(e, periods=[1,5])):
        np.testing.assert_allclose(s, EME(cell(),p).s_parameters(),atol=1e-12)
    s = sweep(e, lengths=[[.5,.1]])[0]
    assert not np.allclose(reference, s)
    assert [r.shape for r in sweep(e, mode_counts=[[1,1],[1,2]])] == [(1,2,2),(1,3,3)]
    assert e.num_periods == 1
    np.testing.assert_allclose(reference,e.s_parameters())


def test_track_both_port_orders_and_phases():
    def factory(wl):
        a, b = wave(), wave(pol=1)
        a.wl, b.wl = wl,wl
        b.neff = 1.5
        left = [a,b] if wl == 1. else [b*1j,a*(-1j)]
        return EME([Layer(Fixed(*m),2,wl,.2) for m in (left,[a,b])])
    result = wavelength_sweep(factory,[1.,1.1,1.2])
    for wl, s in zip([1.,1.1,1.2],result):
        np.testing.assert_allclose(s[2:,:2],np.diag(np.exp(2j*np.pi*.4*np.array([1,1.5])/wl)),atol=1e-10)
