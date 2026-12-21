from emepy.learned import train
from emepy import Strip, Taper
import numpy as np
import pytest

pytestmark = pytest.mark.fast


def test_fit_and_reuse(tmp_path):
    p = tmp_path / "learning.db"
    m = Strip((5, 4))

    def fit(revision):
        return train(m, (0.46, 0.8), p, revision=revision)

    f = fit("v1")
    assert f.accepted and f.new_samples > 0 and len(f.trials) > 1
    assert fit("v1").new_samples == 0
    assert fit("v2").new_samples == f.new_samples
    rng = np.random.default_rng(17)
    for w in rng.uniform(0.46, 0.8, 12):
        np.testing.assert_allclose(f.operators(w), m.operators(w), atol=2e-6)
        np.testing.assert_allclose(
            f.operators(w, derivative=True), m.operators(w, derivative=True), atol=2e-4
        )
    t = Taper(0.5, 0.76, 1.0, 3)
    u, v = t.value_and_grad(m, [0.351, 0.41])
    s, d = t.value_and_grad(f, [0.351, 0.41])
    np.testing.assert_allclose(s, u, atol=1e-7)
    np.testing.assert_allclose(d, v, atol=1e-5)
    np.testing.assert_array_equal(f.operators(0.89), m.operators(0.89))


def test_no_extrapolation(tmp_path):
    m = Strip((5, 4))
    f = train(m, (0.46, 0.8), tmp_path / "learn.db", revision="v", atol=0.0, max_degree=4)
    assert not f.accepted
    np.testing.assert_array_equal(f.operators(0.63), m.operators(0.63))
