"""Projection and pullback for piecewise-constant scalar permittivity maps."""

import numpy as np


def _windows(axis, edges, sine):
    out = np.stack([axis.interval(a, b, sine)[0] for a, b in zip(edges, edges[1:])])
    out = out.astype(np.result_type(out, *axis.sides[sine]))
    # Material at the edge of the window continues through the absorber. It
    # would otherwise end there, and a slab would reflect light.
    for side, (cell, edge) in enumerate(((0, edges[0]), (-1, edges[-1]))):
        if abs(abs(edge) - axis.span / 2) < 1e-9:
            out[cell] = out[cell] + axis.sides[sine][side]
    return out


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
