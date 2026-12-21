import numpy as np
import pytest
from scipy.linalg import block_diag
from emepy import EME, Layer, Source, MSEMpy
from emepy.network import through
from .test_junction import Fixed, wave, x, y
from .test_topology import cell

pytestmark = pytest.mark.fast


@pytest.mark.parametrize("period", [0,1,2])
@pytest.mark.parametrize("direction", [1,-1])
def test_source_and_reflections(period, direction):
    eme = EME(cell(), num_periods=3)
    zsource = period*(.125+.21) + .04
    source = Source(zsource, [.7j], direction)
    z = np.arange(0., 1., .025) + .002
    monitor = eme.add_monitor("xz", sources=[source], grid_z=z, components=["Ex","Hy"])
    eme.propagate([1], [.2j])
    # Independent dense connection system. The injected wave is a jump in the
    # appropriate outgoing channel of an identity two-port.
    blocks, segments = [], []
    start = 0
    for i in range(6):
        if i:
            blocks.append((eme.parts[1] if i%2 else eme.return_join).s_params[0])
        layer = eme.parts[2*(i%2)]
        end = start+layer.length
        if i == 2*period:
            segments.append((len(blocks),start,zsource,layer.modes[0]))
            blocks.append(layer.propagation(zsource-start))
            source_block = len(blocks)
            blocks.append(through(1))
            start = zsource
        segments.append((len(blocks),start,end,layer.modes[0]))
        blocks.append(layer.propagation(end-start))
        start = end
    s = block_diag(*blocks)
    c = np.zeros_like(s)
    for j in range(1,len(s)-1,2):
        c[j,j+1] = c[j+1,j] = 1
    rhs = np.zeros(len(s),complex)
    rhs[0],rhs[-1] = 1,.2j
    rhs[2*source_block + (2 if direction>0 else -1)] = .7j
    incoming = np.linalg.solve(np.eye(len(s))-c@s,rhs)
    for k,lo,hi,mode in segments:
        idx = np.flatnonzero((z >= lo) & (z < hi))
        f = incoming[2*k]*np.exp(2j*np.pi*(z[idx]-lo))
        b = incoming[2*k+1]*np.exp(2j*np.pi*(hi-z[idx]))
        for name, values in (("Ex", f+b),("Hy", f-b)):
            np.testing.assert_allclose(monitor.get_array(name)[-1][0,idx],
                                       values*getattr(mode,name)[0,0], atol=1e-8, rtol=0)


def test_planes_power_and_resampling():
    m = wave()
    m.Ez = 1j*m.Ex
    m.Hz = 2j*m.Ex
    eme = EME([Layer(Fixed(m),1,1.,1.)])
    z = np.array([0.,.25,.5,1.])
    volume = eme.add_monitor("xyz", grid_z=z)
    yz = eme.add_monitor("yz", grid_z=z, components=["Ex","Hy"])
    xy = eme.add_monitor("xy", location=.25)
    eme.propagate([1],[.5])
    assert eme.field_passes == 1
    assert volume.field.shape == (7,5,7,4) and yz.field.shape == (2,7,4)
    np.testing.assert_allclose(volume.get_array("Ex","xy",location=.25)[-1], xy.field[0])
    np.testing.assert_allclose(volume.get_array("Ex","yz",location=0.)[-1], yz.field[0])
    np.testing.assert_allclose(volume.get_array("Ex",grid_x=x[:3],grid_y=y[:2])[-1], volume.field[0,:3,:2])
    np.testing.assert_allclose(abs(volume.field[0,0,0]), [1.5,.5,1.5,1.5])
    np.testing.assert_allclose((yz.field[0]*yz.field[1].conj()).real, .75, atol=1e-12)
    assert len(volume.get_array("Hy", z_range=(.2,.6))[2]) == 2
    eme.propagate([], [1])
    for name, sign in (("Ex",1),("Hy",-1),("Ez",-1j),("Hz",2j)):
        np.testing.assert_allclose(volume.get_array(name)[-1][0,0],sign*np.exp(2j*np.pi*(1-z)),atol=1e-12)


def test_boundaries_and_independent_excitations():
    eme = EME([Layer(Fixed(wave()),1,1.,.5)], num_periods=2)
    def observe(z, k):
        return eme.add_monitor(grid_z=[.25,.75], components=["Ex"], sources=[Source(z,[1],k)])
    a,b,c,d = observe(.5,1), observe(.5,-1), observe(0,1), observe(1,-1)
    eme.propagate()
    for monitor, expected in zip([a,b,c,d],[[0,1j],[1j,0],[1j,-1j],[-1j,1j]]):
        np.testing.assert_allclose(monitor.field[0,0],expected,atol=1e-12)


def test_reuse_and_invalidate():
    def build():
        return Layer(MSEMpy(width=.5, thickness=.22, mesh=28),1,1.55,.2)
    a,b = build(), build()
    eme = EME([a,b])
    initial = eme.s_parameters().copy()
    assert eme.cache.solves == 1
    eme.activated_layers[0][0].modes[0].Ex[:] = 0
    a.length += .1
    assert not np.allclose(eme.s_parameters(),initial)
    assert np.any(eme.activated_layers[0][0].modes[0].Ex)
    assert eme.cache.solves == 1
    a.mode_solver.boundary = "S000"
    eme.s_parameters()
    assert eme.cache.solves == 2
    a.mode_solver.epsfunc.profile[13,13] += .05
    eme.s_parameters()
    assert eme.cache.solves == 3
    eme.reset(False)
    assert len(eme.layers)==2 and eme.network is None
    eme.reset()
    assert not eme.layers and not eme.cache.entries


@pytest.mark.parametrize("p", (1,2,5,10,20,50,1000))
def test_logarithmic_work(p):
    eme = EME(cell(), num_periods=p)
    eme.propagate()
    assert eme.period_products <= 2*int(np.ceil(np.log2(p)))


def test_port_query_preserves_excitation():
    eme = EME(cell())
    monitor = eme.add_monitor(grid_z=[.01,.2], components=["Hy"])
    eme.propagate([], [1j])
    expected = monitor.field.copy()
    new = eme.add_monitor(grid_z=[.1], components=["Ex"])
    eme.s_parameters()
    np.testing.assert_array_equal(monitor.field, expected)
    assert not new.field.any()
    assert not Source(.5,[1],-1).k and not Source(.5,[1],0).k


def test_cache_hit_isolation_and_wavelength_change():
    def guide(wl):
        return Layer(MSEMpy(wl,.5,.22,mesh=28),1,wl,.2)
    eme = EME([guide(1.55),guide(1.55)])
    eme.propagate()
    a,b=eme.activated_layers[0]
    assert not np.shares_memory(a.modes[0].Ex,b.modes[0].Ex)
    b.modes[0].Ex.fill(0)
    eme.propagate()
    assert all(np.any(o.modes[0].Ex) for o in eme.activated_layers[0])
    assert eme.cache.solves==1
    eme.layers=[guide(1.54)]
    eme.s_parameters()
    assert eme.cache.solves==2
