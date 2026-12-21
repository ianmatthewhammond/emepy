"""Checks that a plain install works without the optional packages."""

import subprocess
import sys

import numpy as np

from emepy import MSEMpy

NEFF = [2.435751018777, 1.778673860553, 1.506564405085]


def test_import_without_optional_packages():
    code = (
        "import sys\n"
        "for name in ('torch', 'sklearn', 'tidy3d', 'mpi4py'):\n"
        "    sys.modules[name] = None\n"
        "import emepy\n"
        "assert emepy.EME and emepy.__version__\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_strip_effective_indices():
    """Guards the default grid and subpixel smoothing against silent changes."""
    solver = MSEMpy(1.55, 0.5, 0.22, mesh=80, num_modes=3).solve()
    neff = [np.real(solver.get_mode(i).neff) for i in range(3)]
    np.testing.assert_allclose(neff, NEFF, rtol=1e-8)
