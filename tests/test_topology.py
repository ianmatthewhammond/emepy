"""Direct global connection solve, independent of the star implementation."""
import numpy as np
import pytest
from scipy.linalg import block_diag
from emepy import EME, Layer, ModelTools
from emepy.network import star
from test_junction import Fixed, wave

pytestmark = pytest.mark.fast


def global_s(parts):
    """Solve every internal incoming amplitude simultaneously for both ends."""
    s = block_diag(*(m.s_parameters()[0] for m in parts))
    n = len(s)
    p = np.zeros((n,n))
    offset = 0
    for a,b in zip(parts, parts[1:]):
        offset += a.num_ports
        k = a.right_ports
        assert k == b.left_ports
        p[offset-k:offset,offset:offset+k] = np.eye(k)
        p[offset:offset+k,offset-k:offset] = np.eye(k)
    ext = np.r_[:parts[0].left_ports,n-parts[-1].right_ports:n]
    amplitudes = np.linalg.solve(np.eye(n)-p@s, np.eye(n)[:,ext])
    return (s@amplitudes)[ext], amplitudes


def cell(unequal=False):
    a = Layer(Fixed(wave()),1,1.,.125)
    b = Layer(Fixed(wave(2.,.4),wave(pol=1)),2 if unequal else 1,1.,.21)
    return [a,b]


@pytest.mark.parametrize("periods", [1,2,3,5,50])
@pytest.mark.parametrize("unequal", [False,True])
def test_assembly(periods, unequal, monkeypatch):
    def unexpected(*args):
        raise AssertionError("S-only run invoked field reconstruction")
    monkeypatch.setattr(EME, "field_propagate", unexpected, raising=False)
    layers = cell(unequal)
    periodic = EME(layers, num_periods=periods)
    explicit = EME(layers*periods)
    s = periodic.propagate().s_parameters()[0]
    seq = explicit.propagate().s_parameters()[0]
    reference,_ = global_s(explicit.parts)
    assert periodic.join_count == len(explicit.parts[1::2]) == 2*periods-1
    np.testing.assert_allclose(s, reference, atol=1e-9, rtol=0)
    np.testing.assert_allclose(s, seq, atol=1e-9, rtol=0)
    assert ModelTools.compute(periodic.network, {"right0":1})["left0"] == pytest.approx(s[0,1])
    with pytest.raises(ValueError):
        periodic.s_parameters([1,2])


def test_zero_and_split():
    l = cell()[0]
    s = EME([l], num_periods=5).s_parameters()[0]
    merged = Layer(l.mode_solver,1,1.,5*l.length)
    np.testing.assert_allclose(s, EME([merged]).s_parameters()[0], atol=1e-10)
    np.testing.assert_allclose(s, np.array([[0,1],[1,0]])*np.exp(2j*np.pi*5*l.length), atol=1e-10)


def test_buffer_missing_mode():
    left = Layer(Fixed(wave(),wave(pol=1)),1,1.,.14)
    right = Layer(Fixed(wave(pol=1),wave()),1,1.,.12)
    with pytest.raises(ValueError, match="Increase mode_buffer"):
        EME([left,right],require_partner=True).propagate()
    e = EME([left,right],mode_buffer=1,require_partner=True)
    assert e.s_parameters().shape == (1,2,2)
    assert e.diagnostics[0]["matches"] == [(0,1),(1,0)]
    assert abs(e.full_network.s_params[0,3,0]) == pytest.approx(1.)
    np.testing.assert_allclose(e.s_parameters(),0,atol=1e-12)


def test_invalid_cascade():
    with pytest.raises(np.linalg.LinAlgError):
        star(np.eye(2), np.eye(2), 1)
    with pytest.raises(ValueError):
        star(np.eye(2), np.eye(2), 2)
