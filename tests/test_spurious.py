import numpy as np
import pytest
from emepy import Mode, ModelTools


@pytest.mark.fast
def test_confined_and_uniform_modes():
    x = np.linspace(-2, 2, 21)
    core = np.outer(abs(x) < .5, abs(x) < .5).astype(float)
    modes = [Mode(x=x, y=x, Ex=f, Hy=f, n=core+1) for f in (core, np.ones_like(core))]
    assert not modes[0].check_spurious()
    assert modes[1].check_spurious()
    assert ModelTools.purge_spurious(modes) == modes[:1]
