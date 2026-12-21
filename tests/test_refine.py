import pytest
from emepy.vector import Vector
from emepy.refinement import refine

pytestmark = pytest.mark.fast


def test_refine():
    m = Vector(order=(5, 4), box=(1.6, 1.4), padding=0.5, stretch=0.5)
    orders = [(6, 5), (7, 6), (8, 7), (9, 8)]
    a = refine(m, [0.46, 0.54, 0.46], [0.0], orders, variable=0)
    assert a.converged and a.order == orders[2] and len(a.history) == 4
    assert a.history[-1].stretch != a.history[-2].stretch
    b = refine(m, [0.46, 0.54, 0.46], [0.159], orders[:2], power_tol=0.0, consecutive=1)
    assert not b.converged
    with pytest.raises(ValueError):
        refine(m, [0.46, 0.54, 0.46], [0.159], orders[::-1])
