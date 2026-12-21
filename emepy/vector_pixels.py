"""Projection and pullback for piecewise-constant scalar permittivity maps."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True, eq=False)
class PixelSection:
    """Centers are implicit. epsilon[i,j] fills x interval i and y interval j.

    Pass the physical edges, including both outer edges, in micrometers.
    Outside that rectangle the solver uses its homogeneous cladding.
    """

    x_edges: np.ndarray
    y_edges: np.ndarray
    epsilon: np.ndarray

    def __post_init__(self):
        for name in ("x_edges", "y_edges", "epsilon"):
            a = np.asarray(getattr(self, name))
            if not np.isrealobj(a) or not np.isfinite(a).all():
                raise ValueError("Maps and coordinates must be finite and real")
            if name != "epsilon" and (a.ndim != 1 or len(a) < 2 or not np.all(np.diff(a) > 0)):
                raise ValueError("Expected increasing edges")
            a = np.array(a, float, copy=True)
            a.setflags(write=False)
            object.__setattr__(self, name, a)
        if self.epsilon.shape != (len(self.x_edges) - 1, len(self.y_edges) - 1) or np.any(
            self.epsilon <= 0
        ):
            raise ValueError("Need positive scalar epsilon on each transverse cell")


def _windows(axis, edges, sine):
    return np.stack([axis.interval(a, b, sine)[0] for a, b in zip(edges, edges[1:])])


def project(model, section, bars=None, *, xp=np, epsilon=None):
    """Assemble Q and P, or contract their transposes with a supplied pair."""
    x, y = model._axes
    k = 2 * np.pi / model.wavelength
    base = model.clad**2
    grad, mu, curl, epsz = model._geometry
    eps = section.epsilon if epsilon is None else epsilon
    xs, ys = (_windows(a, b, True) for a, b in ((x, section.x_edges), (y, section.y_edges)))
    xc, yc = (_windows(a, b, False) for a, b in ((x, section.x_edges), (y, section.y_edges)))
    # Normal Ex sees reciprocal permittivity integrated along x separately
    # for each row, and likewise Ey for each column.
    contrast = 1 / eps - 1 / base
    n_x = xp.linalg.inv(x.mass[False] / base + xp.einsum("ij,iab->jab", contrast, xc))
    n_y = xp.linalg.inv(y.mass[False] / base + xp.einsum("ij,jab->iab", contrast, yc))
    n1, n2, n3, n4 = xc.shape[1], ys.shape[1], xs.shape[1], yc.shape[1]
    ez = epsz + xp.einsum("ij,iab,jcd->acbd", eps - base, xs, ys, optimize=True).reshape(epsz.shape)
    iz = xp.linalg.inv(ez)
    if bars is None:
        bx = base * xp.linalg.inv(x.mass[False])
        by = base * xp.linalg.inv(y.mass[False])
        xx = xp.kron(bx, y.mass[True]) + xp.einsum(
            "jab,jcd->acbd", n_x - bx, ys, optimize=True
        ).reshape(n1 * n2, -1)
        yy = xp.kron(x.mass[True], by) + xp.einsum(
            "iab,icd->acbd", xs, n_y - by, optimize=True
        ).reshape(n3 * n4, -1)
        zeros = xp.zeros((len(xx), len(yy)))
        return (
            k * mu - grad @ iz @ grad.T / k,
            k * xp.block([[xx, zeros], [zeros.T, yy]]) - curl / k,
        )
    dp, dq = bars
    # Ordinary transposes because the adjoint pairs reciprocal solutions.
    g = grad @ iz
    dz = (g.T @ dp @ g / k).reshape(n3, n2, n3, n2)
    zz = np.einsum("acbd,iab,jcd->ij", dz, xs, ys, optimize=True)
    dx = k * dq[: n1 * n2, : n1 * n2].reshape(n1, n2, n1, n2)
    dy = k * dq[n1 * n2 :, n1 * n2 :].reshape(n3, n4, n3, n4)
    xx = n_x @ np.einsum("acbd,jcd->jab", dx, ys, optimize=True) @ n_x
    yy = n_y @ np.einsum("acbd,iab->icd", dy, xs, optimize=True) @ n_y
    gx = np.einsum("jab,iab->ij", xx, xc, optimize=True)
    gy = np.einsum("icd,jcd->ij", yy, yc, optimize=True)
    return -0.5 * np.imag(zz + (gx + gy) / eps**2)
