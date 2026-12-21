"""Reconstruct fields from a transverse magnetic eigenvector without ML dependencies."""
import numpy as np

from emepy.tools import interp


def compute_other_fields_2D(neff, Hx, Hy, wl, x, y, boundary, epsfunc):
    """Use the curl discretization of the pinned EMpy backend."""
    from EMpy.modesolvers.FD import VFDModeSolver

    solver = VFDModeSolver(wl, x, y, epsfunc, boundary)
    hz, ex, ey, ez = solver._compute_other_fields([neff], [Hx], [Hy])
    return Hx, Hy, hz[0], ex[0], ey[0], ez[0]


def compute_other_fields(mode, epsfunc_1, epsfunc_2, boundary="0000"):
    """Complete the fields on the ANN grid, then move its origin to the center."""
    x, y = mode.x, mode.y
    _, _, mode.Hz, ex, ey, ez = compute_other_fields_2D(
        mode.neff, mode.Hx, mode.Hy, mode.wl, x, y, boundary, epsfunc_1
    )
    mode.Ex, mode.Ey, mode.Ez = [interp(x, y, x, y, f, True) for f in (ex, ey, ez)]
    mode.x = x - (x[0]+x[-1])/2
    mode.y = y - (y[0]+y[-1])/2
    mode.n = np.sqrt(epsfunc_2(mode.x, mode.y))
