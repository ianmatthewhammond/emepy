import numpy as np
import pytest
from emepy.planar import Planar

pytestmark = pytest.mark.fast


def test_full_profile_pullback():
    model = Planar(20, cells=12)
    x = model.x
    # A smooth asymmetric two-section design. Direction covers every pixel.
    lead = np.where(abs(x) < 0.15, 11.0, 2.1)
    profiles = np.array(
        [
            lead,
            2.2 + 8 * np.exp(-(((x - 0.012) / 0.14) ** 4)),
            2.2 + 8 * np.exp(-(((x + 0.04) / 0.15) ** 4)),
            lead,
        ]
    )
    length = [0.21, 0.33]
    value, g = model.value_and_grad(profiles, length)

    def trial(step, direction):
        trial = profiles.copy()
        trial[1:-1] += step * direction
        return model.solve(trial, length).transmission

    assert value == pytest.approx(trial(0, 0))
    assert g.shape == (2, len(x))
    directions = np.random.default_rng(721).normal(size=(3, *g.shape))
    for d in directions:
        h = 1e-5
        np.testing.assert_allclose((trial(h, d) - trial(-h, d)) / (2 * h), np.sum(g * d), atol=1e-7)


def test_uniform_guide_and_zero_gap():
    model = Planar(20, cells=12)
    lead = np.where(abs(model.x) < 0.15, 11.0, 2.1)
    interior = np.where(abs(model.x) < 0.26, 11.0, 2.1)
    for row in [interior, lead]:
        value, g = model.value_and_grad([lead, row, lead], [0.0])
        assert value == pytest.approx(1.0, abs=1e-11)
        np.testing.assert_array_equal(g, 0.0)
    with pytest.raises(ValueError, match="guided"):
        model.solve([np.ones_like(lead) * model.clad**2, lead], [])
    with pytest.raises(ValueError, match="positive"):
        model.solve([lead, -lead], [])
