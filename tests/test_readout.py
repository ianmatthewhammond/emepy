import numpy as np
import pytest
from emepy import EME, Layer
from emepy.optimization import Optimization
from .test_junction import Fixed, wave

pytestmark = pytest.mark.fast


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
