"""Compare the CPU solver with ElectroMagneticPythonGpu 0.0.0 on Python 3.11."""

import numpy as np
import pytest

from emepy import MSEMpy


@pytest.mark.integration
@pytest.mark.parametrize("boundary, indices", [
    ("0000", [2.518264154415096, 2.004286422922151]),
    ("S0A0", [2.5182637497728337, 2.0043528109768736]),
])
def test_asymmetric_guide(boundary, indices):
    x = np.linspace(-1.2, 1.2, 49)
    y = np.linspace(-0.85, 0.85, 35)
    samples = []

    def eps(u, v):
        samples.append((u, v))
        core = (abs(u[:, None] - 0.052) < 0.25) & (abs(v[None, :] + 0.02) < 0.115)
        return np.where(core, 3.45**2, 1.45**2)

    guide = MSEMpy(x=x, y=y, epsfunc=eps, boundary=boundary, num_modes=2, accuracy=1e-10)
    guide.solve()
    # The finite-difference operator must sample epsilon on cell centers.
    xc, yc = (x[1:] + x[:-1]) / 2, (y[1:] + y[:-1]) / 2
    assert any(np.array_equal(u, xc) and np.array_equal(v, yc) for u, v in samples)
    for i, expected in enumerate(indices):
        raw = guide.solver.modes[i]
        mode = guide.get_mode(i)
        assert mode.neff == pytest.approx(expected, abs=1e-9)
        np.testing.assert_array_equal(mode.x, x)
        np.testing.assert_array_equal(mode.y, y)
        np.testing.assert_allclose(mode.n**2, eps(x, y))
        for axis in "xyz":
            np.testing.assert_array_equal(getattr(mode, "H" + axis), getattr(raw, "H" + axis))
            e = getattr(raw, "E" + axis)
            assert e.shape == (48, 34)
            avg = (e[:-1, :-1] + e[1:, :-1] + e[:-1, 1:] + e[1:, 1:]) / 4
            np.testing.assert_allclose(getattr(mode, "E" + axis)[1:-1, 1:-1], avg, atol=1e-12)


@pytest.mark.fast
def test_cladding_extents():
    guide = MSEMpy(width=0.5, thickness=0.22, mesh=35, subpixel=False,
                   cladding_width=2.4, cladding_thickness=1.7)
    np.testing.assert_allclose([np.ptp(guide.x), np.ptp(guide.y)], [2.4, 1.7])
