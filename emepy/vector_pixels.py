"""Projection and pullback for piecewise-constant scalar permittivity maps."""

from functools import lru_cache

import numpy as np


def _windows(axis, edges, sine):
    out = np.stack([axis.interval(a, b, sine)[0] for a, b in zip(edges, edges[1:])])
    return _continued(axis, edges, out, axis.sides[sine])


def _continued(axis, edges, out, sides):
    out = out.astype(np.result_type(out, *sides))
    # Material at the edge of the window continues through the absorber. It
    # would otherwise end there, and a slab would reflect light.
    for side, (cell, edge) in enumerate(((0, edges[0]), (-1, edges[-1]))):
        if abs(abs(edge) - axis.span / 2) < 1e-9:
            out[cell] = out[cell] + sides[side]
    return out


def _curved_axis(axis, curvature, center):
    """Points, weights and the factor h = 1 - curvature (x - center) on the padded sides."""
    pieces = []
    if not axis.padding:
        return pieces
    t, w = np.polynomial.legendre.leggauss(2 * len(axis.k) + 12)
    u = (1 + t) / 2
    for sign in (-1, 1):
        # The stretched coordinate continues the bend into the absorber.
        x = sign * (axis.span / 2 + axis.padding * u)
        far = x + 1j * sign * axis.stretch * axis.padding * u**3 / 3
        pieces.append((x, w * axis.padding / 2 * (1 + 1j * axis.stretch * u**2), 1 - curvature * (far - center)))
    return pieces


@lru_cache(maxsize=64)
def _curved(model, curvature, center):
    """Products of the x functions weighted by h and 1/h: over everything, and over each absorber.

    Length along a bend is h times the length along its axis. In the bend's own
    coordinates Maxwell's equations are those of a straight guide in which
    transverse material constants are multiplied by h and longitudinal ones
    divided by it. Transverse fields keep their meaning, so bent and straight
    sections join without any approximation.
    """
    axis = model._axes[0]
    reach = max(abs(s * axis.full / 2 - center) for s in (-1, 1))
    if min(1 - curvature * (s * axis.full / 2 - center) for s in (-1, 1)) < 0.05:
        raise ValueError(f"The bend is too tight. Its radius of {1 / abs(curvature):.3g} µm must exceed the solver "
                         f"window, which reaches {reach:.3g} µm from the axis")
    pieces = _curved_axis(axis, curvature, center)
    out = {}
    for sine in (True, False):
        for power in (1, -1):
            sides = [(v * (weight * h**power)) @ v.T for v, weight, h in
                     ((axis.values(x, sine), weight, h) for x, weight, h in pieces)] or [0.0, 0.0]
            total = _weighted(axis, -axis.span / 2, axis.span / 2, sine, curvature, center, power)
            out[sine, power] = total + sides[0] + sides[1], sides
    return out


def _weighted(axis, a, b, sine, curvature, center, power):
    """Integral of f_i f_j h**power between a and b."""
    t, w = np.polynomial.legendre.leggauss(int(np.ceil(axis.k[-1] * (b - a))) + 16)
    x = (a + b) / 2 + (b - a) / 2 * t
    v = axis.values(x, sine)
    return (v * (w * (b - a) / 2 * (1 - curvature * (x - center)) ** power)) @ v.T


def _bent(model, section):
    """The x integrals and the fixed operators for a bent section."""
    from scipy.linalg import block_diag

    x, y = model._axes
    curved = _curved(model, section.curvature, section.axis)
    mass = {key: total for key, (total, _) in curved.items()}
    pairs = list(zip(section.x_edges, section.x_edges[1:]))

    def windows(sine, power):
        inside = [_weighted(x, a, b, sine, section.curvature, section.axis, power) for a, b in pairs]
        return _continued(x, section.x_edges, np.stack(inside), curved[sine, power][1])

    ix, iy = np.eye(len(x.k)), np.eye(len(y.k))
    curl = np.hstack([-np.kron(ix, np.diag(y.k)[:, y.nonzero]), np.kron(np.diag(x.k)[:, x.nonzero], iy)])
    mu = block_diag(np.kron(mass[False, 1], np.linalg.inv(y.mass[True])),
                    np.kron(np.linalg.inv(mass[True, -1]), y.mass[False]))
    inv_mu_z = np.kron(np.linalg.inv(mass[False, -1]), np.linalg.inv(y.mass[False]))
    epsz = np.kron(mass[True, -1], y.mass[True]) * model.clad**2
    return (mu, curl.T @ inv_mu_z @ curl, epsz, mass[False, -1], mass[True, 1],
            windows(False, -1), windows(True, 1), windows(True, -1))


def project(model, section, bars=None, *, xp=np, epsilon=None):
    """Assemble Q and P, or contract their transposes with a supplied pair."""
    x, y = model._axes
    k = 2 * np.pi / model.wavelength
    base = model.clad**2
    grad, mu, curl, epsz = model._geometry
    eps = section.epsilon if epsilon is None else epsilon
    xs, ys = (_windows(a, b, True) for a, b in ((x, section.x_edges), (y, section.y_edges)))
    xc, yc = (_windows(a, b, False) for a, b in ((x, section.x_edges), (y, section.y_edges)))
    # The x integrals for Ex, Ey and Ez differ only in a bend.
    mass_x, mass_y, xz = x.mass[False], x.mass[True], xs
    if section.curvature:
        if bars is not None:
            raise ValueError("Derivatives for each pixel are not available in a bend")
        mu, curl, epsz, mass_x, mass_y, xc, xs, xz = _bent(model, section)
    # Normal Ex sees reciprocal permittivity integrated along x separately
    # for each row, and likewise Ey for each column.
    contrast = 1 / eps - 1 / base
    n_x = xp.linalg.inv(mass_x / base + xp.einsum("ij,iab->jab", contrast, xc))
    n_y = xp.linalg.inv(y.mass[False] / base + xp.einsum("ij,jab->iab", contrast, yc))
    n1, n2, n3, n4 = xc.shape[1], ys.shape[1], xs.shape[1], yc.shape[1]
    ez = epsz + xp.einsum("ij,iab,jcd->acbd", eps - base, xz, ys, optimize=True).reshape(epsz.shape)
    iz = xp.linalg.inv(ez)
    if bars is None:
        bx = base * xp.linalg.inv(mass_x)
        by = base * xp.linalg.inv(y.mass[False])
        xx = xp.kron(bx, y.mass[True]) + xp.einsum(
            "jab,jcd->acbd", n_x - bx, ys, optimize=True
        ).reshape(n1 * n2, -1)
        yy = xp.kron(mass_y, by) + xp.einsum(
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
