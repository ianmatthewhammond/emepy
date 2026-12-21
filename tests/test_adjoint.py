"""Analytic length gradients of an EME network against finite differences."""

import numpy as np
import pytest

from emepy import EME, Layer
from test_junction import Fixed, wave
from test_topology import cell

pytestmark = pytest.mark.fast


@pytest.mark.parametrize("periods", [1, 2, 7, 50])
def test_periodic_with_unequal_modes(periods):
    gradient = EME(cell(True), num_periods=periods, tolerance=None).network_gradient(source=1, target=0)
    d = 1e-7

    def value(j, delta):
        layers = cell(True)
        layers[j].length += delta
        return abs(EME(layers, periods, tolerance=None).s_parameters()[0, 0, 1]) ** 2

    for j, slope in enumerate(gradient.lengths):
        np.testing.assert_allclose(slope, (value(j, d) - value(j, -d)) / (2 * d), atol=4e-7, rtol=1e-6)


def test_buffer_modes():
    def device(length):
        aux = wave(pol=1)
        aux.neff = 1.2
        layers = [Layer(Fixed(wave(z), aux), 1, 1.0, l) for z, l in [(1, .15), (2, length), (1, .19)]]
        return EME(layers, 3, mode_buffer=1, tolerance=None)

    def value(x):
        return abs(device(x).s_parameters()[0, 1, 0]) ** 2

    slope = device(.2).network_gradient().lengths[1]
    np.testing.assert_allclose(slope, (value(.2 + 1e-7) - value(.2 - 1e-7)) / 2e-7, atol=4e-7)
