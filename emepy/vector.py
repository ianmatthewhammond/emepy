"""Experimental full-vector Fourier EME with matched outer layers.

Coordinates are x, y transverse and z longitudinal. All dimensions are in
micrometers. Ex even in both transverse axes when symmetry=True. PEC walls
terminate the complex stretched layers. See docs/vector.md.
"""

import warnings
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from types import SimpleNamespace

import numpy as np
from scipy.linalg import block_diag, eig, eigh_tridiagonal

from .materials import Si, SiO2
from .mode import lower_left_lobe
from .spectral import cascade, interface, pair_integrals
from .network import repeat
from .periodic import scatter
from .sections import CrossSection, PixelSection
from .vector_pixels import project


@dataclass(frozen=True)
class Rectangle:
    """One axis-aligned core, specified by full dimensions and center."""

    width: float
    height: float
    x: float = 0.0
    y: float = 0.0
    index: float | None = None


@dataclass
class _Basis:
    beta: np.ndarray
    e: np.ndarray
    h: np.ndarray
    count: int
    model: object
    raw_beta: np.ndarray  # eigenvalues before the guided part is made real
    cutoff: float  # light with a lower propagation constant escapes sideways
    leaky: bool = False  # bends radiate, so their guided modes do decay
    rows: np.ndarray | None = None  # which mirror symmetry each trace row and each mode belongs to
    columns: np.ndarray | None = None

    @property
    def decay(self):
        """Largest imaginary effective index removed from a guided mode."""
        k = 2 * np.pi / self.model.wavelength
        return float(np.max(abs(self.raw_beta[: self.count].imag), initial=0.0) / k)

    @property
    def trace_space(self):
        m = self.model
        return ("vector", m.order, m.box, m.symmetry, m.wavelength, m.padding, m.stretch, m.walls)


def slab_index(edges, epsilon, wavelength, points=1200, reach=2.0):
    """Largest effective index of a layered slab whose outer layers go on forever."""
    lowest = np.sqrt(max(epsilon[0], epsilon[-1]))
    if np.max(epsilon) <= lowest**2 * (1 + 1e-12):
        return float(lowest)
    z = np.linspace(edges[0] - reach, edges[-1] + reach, points)
    step = z[1] - z[0]
    # Average each cell so that thin layers keep their optical thickness.
    fine = z[:, None] + step * (np.arange(8) - 3.5) / 8
    values = np.asarray(epsilon)[np.clip(np.searchsorted(edges, fine) - 1, 0, len(epsilon) - 1)].mean(axis=1)
    k = 2 * np.pi / wavelength
    top = eigh_tridiagonal(k**2 * values - 2 / step**2, np.full(points - 1, 1 / step**2), eigvals_only=True,
                           select="i", select_range=(points - 1, points - 1))[0]
    return float(max(lowest, np.sqrt(max(top, 0.0)) / k))


GATHER = 3.0  # how much faster the even coordinate runs at a wall
WALL_REACH = 0.05  # µm around a wall
_gauss = lru_cache(maxsize=None)(np.polynomial.legendre.leggauss)


class _Axis:
    """Cosines and sines on one axis, optionally packed more densely around some points.

    Fields jump or peak at the walls of a guide, and even waves need many
    harmonics for that. With walls, the waves are even in a coordinate u(x) that
    runs GATHER times faster at each wall. The integrals over x stay what they
    are, because the factor from Maxwell's equations and the one from the
    integration variable cancel. Fields in the basis are then those along u.
    """

    def __init__(self, indices, span, padding, stretch, walls=()):
        self.walls = np.asarray(walls, float)
        self.span, self.padding, self.stretch = span, padding, stretch
        self.full = span + 2 * padding
        self.k = np.pi * indices / self.full
        self.nonzero = indices > 0
        self.norm = np.sqrt(np.where(self.nonzero, 2.0, 1.0) / self.full)
        # Trigonometric functions start at the left corner. The absorbing
        # stretch is quadratic in distance into the cladding extension.
        self.mass, self.sides = {}, {}
        for sine in (True, False):
            n = sum(self.nonzero) if sine else len(indices)
            matrix = self.interval(-self.full / 2, self.full / 2, sine)[0] if len(self.walls) else np.eye(n)
            self.sides[sine] = [self.interval(a, a + padding, sine)[0] if padding else np.zeros((n, n))
                                for a in (-self.full / 2, span / 2)]
            if stretch:
                for side, (a, b) in enumerate(((-self.full / 2, -span / 2), (span / 2, self.full / 2))):
                    x, w = self.nodes(a, b)
                    v, u = self.values(x, sine), (abs(x) - span / 2) / padding
                    absorbed = 1j * (v * (w * u * u * stretch)) @ v.T
                    self.sides[sine][side] = self.sides[sine][side] + absorbed
                    matrix = matrix + absorbed
            self.mass[sine] = matrix

    def values(self, x, sine):
        wave = self.k[self.nonzero] if sine else self.k
        norm = self.norm[self.nonzero] if sine else self.norm
        return norm[:, None] * (np.sin if sine else np.cos)(wave[:, None] * (self.even(x) + self.full / 2))

    def _raw(self, x):
        away = (np.asarray(x, float)[..., None] - self.walls) / WALL_REACH
        return x + GATHER * WALL_REACH * np.sum(np.arctan(away), axis=-1), 1 + GATHER * np.sum(1 / (1 + away**2), axis=-1)

    def even(self, x):
        """The coordinate in which the waves are even."""
        if not len(self.walls):
            return x
        (lo, hi), _ = self._raw(np.array([-self.full / 2, self.full / 2]))
        return (self._raw(x)[0] - lo) * self.full / (hi - lo) - self.full / 2

    def density(self, x):
        """Resolution at x compared to even waves."""
        if not len(self.walls):
            return np.ones(np.shape(x))
        (lo, hi), _ = self._raw(np.array([-self.full / 2, self.full / 2]))
        return self._raw(x)[1] * self.full / (hi - lo)

    def merged(self, other):
        """Points and weights over the whole axis that suit the waves of both."""
        half = self.full / 2
        near = (np.r_[self.walls, other.walls][:, None] + WALL_REACH * np.array([-3, -1, 0, 1, 3])).ravel()
        cuts = np.unique(np.r_[-half, near[abs(near) < half], half])
        pieces = [max((a.nodes(lo, hi) for a in (self, other)), key=lambda piece: len(piece[0]))
                  for lo, hi in zip(cuts, cuts[1:])]
        return tuple(np.concatenate(v) for v in zip(*pieces))

    def nodes(self, a, b):
        """Points and weights that integrate products of two waves from a to b."""
        cuts = self.walls[:, None] + WALL_REACH * np.array([-3, -1, 0, 1, 3])
        cuts = np.unique(np.r_[a, cuts[(cuts > a) & (cuts < b)], b])
        x, w = [], []
        for lo, hi in zip(cuts, cuts[1:]):
            waves = self.k[-1] * float(self.even(hi) - self.even(lo))
            t, weight = _gauss(int(np.ceil(waves)) + (20 if len(self.walls) else 16))
            x.append((lo + hi) / 2 + (hi - lo) / 2 * t)
            w.append((hi - lo) / 2 * weight)
        return np.concatenate(x), np.concatenate(w)

    def interval(self, a, b, sine, da=0.0, db=0.0):
        wave = self.k[self.nonzero] if sine else self.k
        norm = self.norm[self.nonzero] if sine else self.norm

        def integral(q):
            return (
                (b - a) * np.cos(q * ((a + b + self.full) / 2)) * np.sinc(q * (b - a) / (2 * np.pi))
            )

        if len(self.walls):
            x, w = self.nodes(a, b)
            v = self.values(x, sine)
            win = (v * w) @ v.T
        else:
            one = integral(wave[:, None] - wave)
            two = integral(wave[:, None] + wave)
            win = np.outer(norm, norm) * (one - two if sine else one + two) / 2
        if not (da or db):
            return win, np.zeros_like(win)
        edges = self.values(np.array([a, b]), sine)
        return win, (edges * np.array([-da, db])) @ edges.T


@dataclass(frozen=True)
class Vector:
    """Full transverse mode matching with a finite complex coordinate stretch.

    box is the physical width and height excluding padding on each side.
    A numeric section is a centered strip of the given width. More general
    sections are disjoint Rectangles or tuples thereof, with symmetry=False.

    padding is the thickness of the absorber, or one for x and one for y.

    walls are points on x and on y around which the basis is denser. They make
    corners and small steps converge with far fewer functions.

    symmetry selects modes whose Ex is even in both axes. A pair such as
    (False, True) applies it to x and y separately.

    A guided mode of a lossless guide cannot decay, but a finite basis gives it
    a small imaginary propagation constant. lossless=True removes that part.
    It would otherwise act as absorption that grows with device length.
    """

    order: tuple = (10, 9)
    box: tuple = (1.6, 1.4)
    padding: float | tuple = 0.5
    stretch: float = 1.0
    symmetry: bool | tuple = True
    wavelength: float = 1.55
    height: float = 0.22
    core: float | None = None
    clad: float | None = None
    guided_tol: float = 0.01
    strict: bool = False
    gain_tol: float = 1e-3
    lossless: bool = True
    walls: tuple = ((), ())

    def __post_init__(self):
        if not np.isfinite(self.gain_tol) or self.gain_tol < 0:
            raise ValueError("Expected a finite nonnegative gain tolerance")
        if len(self.order) != 2 or any(
            not isinstance(n, (int, np.integer)) or n < 2 for n in self.order
        ):
            raise ValueError("Use two integer orders >= 2")
        object.__setattr__(self, "order", tuple(self.order))
        object.__setattr__(self, "box", tuple(self.box))
        pair = self.symmetry if isinstance(self.symmetry, tuple) else (self.symmetry,) * 2
        if len(pair) != 2 or any(type(v) is not bool for v in pair):
            raise ValueError("symmetry is a bool or a pair of bools")
        object.__setattr__(self, "symmetry", pair)
        walls = tuple(tuple(float(v) for v in points) for points in self.walls)
        if len(walls) != 2 or any(not abs(v) < b / 2 for points, b in zip(walls, self.box) for v in points):
            raise ValueError("Give walls for x and for y, inside the box")
        if any(even and not np.allclose(sorted(p), sorted(-v for v in p)) for even, p in zip(pair, walls)):
            raise ValueError("Walls must be symmetric on an axis with symmetry")
        object.__setattr__(self, "walls", walls)
        if self.core is None:
            object.__setattr__(self, "core", float(Si(self.wavelength)))
        if self.clad is None:
            object.__setattr__(self, "clad", float(SiO2(self.wavelength)))
        vals = np.asarray(
            [*self.box, self.height, self.wavelength, self.clad, self.core, self.guided_tol]
        )
        if (
            len(self.box) != 2
            or not np.isrealobj(vals)
            or not np.all(np.isfinite(vals) & (vals > 0))
        ):
            raise ValueError("Expected finite positive real dimensions, tolerance and indices")
        pads = np.atleast_1d(self.padding)
        if len(pads) not in (1, 2) or not (np.all((0 <= pads) & (pads < np.inf)) and 0 <= self.stretch < np.inf) or (
            self.stretch and not np.all(pads)
        ):
            raise ValueError("Positive stretch requires padding")

    @cached_property
    def _axes(self):
        nx, ny = self.order
        ix = 2 * np.arange(nx) if self.symmetry[0] else np.arange(nx + 1)
        iy = 2 * np.arange(ny) + 1 if self.symmetry[1] else np.arange(ny + 1)
        return tuple(_Axis(i, s, p, self.stretch, w)
                     for i, s, p, w in zip((ix, iy), self.box, np.broadcast_to(self.padding, 2), self.walls))

    def _rects(self, section):
        if isinstance(section, CrossSection):
            section = section.pixels(self.box, self.clad)
        if isinstance(section, PixelSection):
            maps = (section.epsilon, section.epsilon.T)
            if self.symmetry[0] and section.curvature:
                raise ValueError("A bend is not symmetric in x. Set symmetry=False on that axis, or excitation=\"all\"")
            for even, edges, eps in zip(self.symmetry, (section.x_edges, section.y_edges), maps):
                if even and not (np.allclose(edges, -edges[::-1]) and np.allclose(eps, eps[::-1])):
                    raise ValueError("Map is not symmetric. Set symmetry=False on that axis, or excitation=\"all\"")
            if any(
                2 * max(abs(edges)) > s * (1 + 1e-12)
                for edges, s in zip((section.x_edges, section.y_edges), self.box)
            ):
                raise ValueError("The sampled map must fit inside the physical box")
            return section
        if np.isscalar(section):
            section = Rectangle(section, self.height)
        rects = (section,) if isinstance(section, Rectangle) else tuple(section)
        for j, r in enumerate(rects):
            if not isinstance(r, Rectangle):
                raise ValueError("Use a width, Rectangle or tuple of Rectangles")
            idx = self.core if r.index is None else r.index
            vals = np.array([r.width, r.height, idx, r.x, r.y])
            if not np.isrealobj(vals) or not np.isfinite(vals).all() or min(vals[:3]) <= 0:
                raise ValueError("Invalid dimensions or index")
            if r.width + 2 * abs(r.x) >= self.box[0] or r.height + 2 * abs(r.y) >= self.box[1]:
                raise ValueError("Dielectric must be inside the physical box")
            if (self.symmetry[0] and r.x) or (self.symmetry[1] and r.y):
                raise ValueError("Off-center rectangles require symmetry=False")
            for other in rects[:j]:
                if (
                    2 * abs(other.x - r.x) < other.width + r.width
                    and 2 * abs(other.y - r.y) < other.height + r.height
                ):
                    raise ValueError("Overlapping rectangles")
        return rects

    @cached_property
    def _geometry(self):
        x, y = self._axes
        # Ez on sine-sine, Hz on cosine-cosine. Ex and Hy use cosine-sine.
        dx = np.diag(x.k)[:, x.nonzero]
        dy = np.diag(y.k)[:, y.nonzero]
        ix, iy = np.eye(len(x.k)), np.eye(len(y.k))
        grad = np.vstack(
            [np.kron(dx, iy[y.nonzero][:, y.nonzero]), np.kron(ix[x.nonzero][:, x.nonzero], dy)]
        )
        curl = np.hstack([-np.kron(ix, dy), np.kron(dx, iy)])
        mx, my = x.mass, y.mass
        mu = block_diag(
            np.kron(mx[False], np.linalg.inv(my[True])), np.kron(np.linalg.inv(mx[True]), my[False])
        )
        inv_mu_z = np.kron(np.linalg.inv(mx[False]), np.linalg.inv(my[False]))
        epsz = np.kron(mx[True], my[True]) * self.clad**2
        return grad, mu, curl.T @ inv_mu_z @ curl, epsz

    def _normal(self, rects, direction, tangent):
        # Project 1/epsilon along the normal axis for each slab of constant
        # cross section on the second axis. Invert before integrating there.
        a, b = self._axes if direction == 0 else self._axes[::-1]
        kron = np.kron if direction == 0 else lambda u, v: np.kron(v, u)
        base = a.mass[False] / self.clad**2
        baseline = np.linalg.inv(base)
        result = kron(baseline, b.mass[True])
        dresult = np.zeros_like(result)
        windows = []
        edges = {}
        for ax, ay, index in rects:
            u, v = (ax, ay) if direction == 0 else (ay, ax)
            win, dwin = a.interval(*u[:2], False, *u[2:])
            jump = 1 / index**2 - 1 / self.clad**2
            windows.append((jump * win, jump * dwin, v[:2]))
            for z, dz in zip(v[:2], v[2:]):
                if z in edges and edges[z] != dz:
                    raise ValueError("Tied moving walls require a shared perturbation")
                edges[z] = dz
        keys = sorted(edges)
        for lo, hi in zip(keys, keys[1:]):
            active = [(w, dw) for w, dw, (left, right) in windows if left <= lo and hi <= right]
            if not active:
                continue
            normal = np.linalg.inv(base + sum(w for w, _ in active))
            win, dwin = b.interval(lo, hi, True, edges[lo], edges[hi])
            result += kron(normal - baseline, win)
            if tangent:
                dn = -normal @ sum(dw for _, dw in active) @ normal
                dresult += kron(normal - baseline, dwin) + kron(dn, win)
        return dresult if tangent else result

    def operators(self, section, *, derivative=False):
        """Return P,Q or their derivatives for one wall parameter."""
        rects = self._rects(section)
        if isinstance(rects, PixelSection):
            if derivative:
                raise ValueError("Use pixel_vjp for sampled maps")
            return project(self, rects)
        x, y = self._axes
        grad, mu, curl_term, epsz0 = self._geometry
        epsz = epsz0.copy()
        depsz = np.zeros_like(epsz)
        k = 2 * np.pi / self.wavelength
        if derivative is True:
            derivative = (0, "width")
        if derivative is not False:
            j, name = derivative
            if (
                not isinstance(j, (int, np.integer))
                or not 0 <= j < len(rects)
                or name not in ("width", "height", "x", "y")
            ):
                raise ValueError("Unknown rectangle coordinate")
            derivative = (j, name)
            if name in ("x", "y") and self.symmetry["xy".index(name)]:
                raise ValueError("Moving a center requires symmetry=False")
        regions = []
        for i, r in enumerate(rects):

            def walls(c, size, pos, dim):
                dc = int(derivative == (i, pos))
                dw = 0.5 * int(derivative == (i, dim))
                return c - size / 2, c + size / 2, dc - dw, dc + dw

            ax = walls(r.x, r.width, "x", "width")
            ay = walls(r.y, r.height, "y", "height")
            cx, dx = x.interval(*ax[:2], True, *ax[2:])
            cy, dy = y.interval(*ay[:2], True, *ay[2:])
            index = self.core if r.index is None else r.index
            regions.append((ax, ay, index))
            delta = index**2 - self.clad**2
            epsz += delta * np.kron(cx, cy)
            if derivative:
                depsz += delta * (np.kron(cx, dy) + np.kron(dx, cy))
        inv_z = np.linalg.inv(epsz)
        et = block_diag(*(self._normal(regions, d, derivative) for d in (0, 1)))
        if derivative:
            return grad @ inv_z @ depsz @ inv_z @ grad.T / k, k * et
        return k * mu - grad @ inv_z @ grad.T / k, k * et - curl_term / k

    def modes(self, section):
        """Find outgoing modes. Exterior ports are guided modes only."""
        p, q = self.operators(section)
        eigvals, e, rows, columns = self._eigen(p, q)
        beta = np.sqrt(eigvals.astype(complex))
        k0 = 2 * np.pi / self.wavelength
        if np.min(abs(beta)) < 1.0e-6 * k0:
            raise ValueError("Channel near cutoff. Increase the transverse order or change the box")
        return self._sorted(section, beta, e, q, rows, columns)

    def guided(self, section, q, products, parts):
        """Only the guided modes, from the blocks of PQ on the rows of each mirror symmetry."""
        from .march import _leading

        k0 = 2 * np.pi / self.wavelength
        index = np.sqrt(np.max(section.pixels(self.box, self.clad).epsilon))
        cutoff = k0 * self._escape(section)
        rows, betas, fields, columns = np.empty(len(q), int), [], [], []
        for number, (part, m) in enumerate(zip(parts, products)):
            top = self._highest.get(number)
            beta, inside = _leading(m, 1.03 * top if top else k0 * index, cutoff)
            if top and (not len(beta) or np.max(beta.real) > 1.02 * top):
                # The guess from the previous section was too low.
                beta, inside = _leading(m, k0 * index, cutoff)
            if len(beta):
                self._highest[number] = np.max(beta.real)
            if len(beta) > 1:
                # Modes are orthogonal under Q. Settle that among those found, which also
                # squares the error of their propagation constants.
                own = q[np.ix_(part, part)] @ inside
                squares, mix = eig(own.T @ (m @ inside), own.T @ inside)
                beta, inside = np.sqrt(squares), inside @ mix
            e = np.zeros((len(q), len(beta)), complex)
            e[part] = inside
            rows[part] = number
            betas.append(beta)
            fields.append(e)
            columns.append(np.full(len(beta), number))
        if section.curvature:
            straight = replace(section, curvature=0.0)
            if straight not in self._straight_modes:
                p, other = self.operators(straight)
                whole = [np.arange(len(p))]
                self.guided(straight, other, [p @ other], whole)
        found = self._sorted(section, np.concatenate(betas), np.hstack(fields), q, rows, np.concatenate(columns))
        n = found.count
        return replace(found, beta=found.beta[:n], raw_beta=found.raw_beta[:n], e=found.e[:, :n], h=found.h[:, :n],
                       columns=found.columns[:n])

    def _sorted(self, section, beta, e, q, rows, columns):
        """Normalized modes, the guided ones first."""
        leaky = bool(getattr(section, "curvature", 0.0))
        k0 = 2 * np.pi / self.wavelength
        cutoff = k0 * self._escape(section)
        # Radiation loses light. A mode that seems to gain some is a guided one
        # that the basis does not resolve well yet. A wave just above the cutoff
        # that loses more than its distance from it belongs to a slab.
        loss = beta.imag / k0
        guided = (beta.real > cutoff) & (loss < np.minimum(self.guided_tol, (beta.real - cutoff) / k0)) & (loss > -5 * self.guided_tol)
        # A finite basis can give a wave that travels forward a slightly negative
        # decay. Only turn around waves that really decay backward.
        beta[(beta.real + beta.imag < 0) & ~guided] *= -1
        sort = np.lexsort((-beta.real, ~guided))
        e, beta, columns = e[:, sort], beta[sort], columns[sort]
        h = (q @ e) / beta
        n = int(guided.sum())
        # Exterior repeated eigenvalues require a reciprocal orthonormal
        # basis. The transpose is bilinear even in the stretched layers.
        for j in range(n):
            for i in np.flatnonzero(abs(beta[:j] - beta[j]) < 1.0e-10 * k0):
                coupling = e[:, i] @ h[:, j] / (e[:, i] @ h[:, i])
                e[:, j] -= coupling * e[:, i]
                h[:, j] -= coupling * h[:, i]
            if abs(e[:, j] @ h[:, j]) < 1.0e-12:
                raise ValueError("Defective guided modal block")
        # Interior evanescent modes can be arbitrarily scaled. Normalize
        # with a positive norm so no reactive flux square root is required.
        scale = np.sqrt(np.linalg.norm(e, axis=0) * np.linalg.norm(h, axis=0)).astype(complex)
        scale[:n] = np.sqrt(np.sum(e[:, :n] * h[:, :n], axis=0))
        e, h = e / scale, h / scale
        if n:
            gram = e[:, :n].T @ h[:, :n]
            if np.linalg.norm(gram - np.eye(n), np.inf) > 1.0e-7:
                raise ValueError("Unresolved guided modal cluster")
            sign = self._signs(h[:, :n].real)
            e[:, :n] *= sign
            h[:, :n] *= sign
        raw = beta.copy()
        if self.lossless:
            if leaky:
                # The finite basis also decays the modes of the straight guide,
                # which should not. What the bend adds to that is real loss. The
                # ratio accounts for the length of the path that the mode takes.
                false = self._straight(section)[0][:n]
                beta[: len(false)] -= 1j * false.imag * beta[: len(false)].real / false.real
            else:
                beta[:n] = beta[:n].real
            beta = beta.real + 1j * np.maximum(beta.imag, 0)
        if not leaky and isinstance(section, CrossSection):
            self._straight_modes[section] = raw[:n], e[:, :n].copy(), h[:, :n].copy()
        return _Basis(beta, e, h, n, self, raw, cutoff, leaky, rows, columns)

    def _eigen(self, p, q):
        """Eigenvalues and vectors of PQ, one parity at a time where a mirror plane separates them.

        The last two results tell the parity of each row and each vector.
        """
        x, y = self._axes
        waves = [np.rint(a.k * a.full / np.pi).astype(int) for a in (x, y)]
        # Ex and Hy are cosines in x and sines in y. Ey and Hx are the reverse.
        rows = [np.meshgrid(waves[0], waves[1][y.nonzero], indexing="ij"),
                np.meshgrid(waves[0][x.nonzero], waves[1], indexing="ij")]
        parts = [np.arange(len(p))]
        for axis in (0, 1):
            odd = np.concatenate([number[axis].ravel() for number in rows]) % 2 == 1
            if self.symmetry[axis]:
                continue
            mixed = max(np.max(abs(m[np.ix_(a, b)])) / np.max(abs(m)) for m in (p, q) for a, b in ((odd, ~odd), (~odd, odd)))
            if mixed < 1e-10:
                parts = [part[odd[part] == side] for part in parts for side in (False, True)]
        if len(parts) == 1:
            return *eig(p @ q), np.zeros(len(p), int), np.zeros(len(p), int)
        values, vectors = np.empty(len(p), complex), np.zeros(p.shape, complex)
        start, rows, columns = 0, np.empty(len(p), int), np.empty(len(p), int)
        for number, part in enumerate(parts):
            block = np.ix_(part, part)
            stop = start + len(part)
            values[start:stop], vectors[part, start:stop] = eig(p[block] @ q[block])
            rows[part], columns[start:stop] = number, number
            start = stop
        return values, vectors, rows, columns

    def _between(self, other):
        """For Ex and for Ey, the matrices on x and y that bring them from another basis into this one."""
        if self.walls > other.walls:
            # The way back is the exact inverse, so that a mirrored device gives mirrored results.
            return [[np.linalg.inv(m) for m in pair] for pair in other._between(self)]

        def between(a, b, sine, along):
            # Fields along the axis scale with the map. The others do not.
            x, w = a.merged(b)
            u, v = a.values(x, sine), b.values(x, sine)
            return (u * (w * (b if along else a).density(x))) @ v.T

        return [[np.eye(sum(a.nonzero) if sine else len(a.k)) if np.array_equal(a.walls, b.walls)
                 else between(a, b, sine, not sine) for a, b, sine in zip(self._axes, other._axes, sines)]
                for sines in ((False, True), (True, False))]

    def turning(self, other, part):
        """A function that brings Hy and Hx from another basis into this one, for the rows in part."""
        blocks, pieces, start = self._between(other), [], 0
        for mx, my in blocks:
            size = len(mx) * len(my)
            own = part[(part >= start) & (part < start + size)] - start
            ix, iy = np.unique(own // len(my)), np.unique(own % len(my))
            assert len(ix) * len(iy) == len(own)
            pieces.append([np.linalg.inv(m).T[np.ix_(i, i)] for m, i in ((mx, ix), (my, iy))])
            start += size

        def turn(fields):
            out, start = [], 0
            for mx, my in pieces:
                stop = start + len(mx) * len(my)
                grid = my @ fields[start:stop].reshape(len(mx), len(my), -1)
                out.append(np.tensordot(mx, grid, 1).reshape(stop - start, -1))
                start = stop
            return np.vstack(out)

        return turn

    def express(self, layer):
        """The fields of a layer solved with other walls, in the basis of this one.

        The two bases describe the same fields, up to what neither resolves.
        Power and reciprocity survive exactly, because magnetic fields change
        with the inverse transpose of what changes electric fields.
        """
        blocks = self._between(layer.model)
        split = len(blocks[0][0]) * len(blocks[0][1])

        def apply(fields, inverse):
            out = []
            for part, (mx, my) in zip((fields[:split], fields[split:]), blocks):
                if inverse:
                    mx, my = (np.linalg.inv(m).T for m in (mx, my))
                grid = part.reshape(len(mx), len(my), -1)
                out.append(np.einsum("ab,bcm->acm", mx, np.einsum("cd,bdm->bcm", my, grid, optimize=True),
                                     optimize=True).reshape(part.shape))
            return np.vstack(out)

        return replace(layer, e=apply(layer.e, False), h=apply(layer.h, True), model=self)

    @cached_property
    def _highest(self):
        """Largest propagation constant of the last section, for each mirror symmetry."""
        return {}

    @cached_property
    def _straight_modes(self):
        return {}

    def _straight(self, section):
        """Eigenvalues and fields of the guided modes without the bend."""
        straight = replace(section, curvature=0.0)
        if not isinstance(straight, CrossSection):
            basis = self.modes(straight)
            return basis.raw_beta[: basis.count], basis.e[:, : basis.count], basis.h[:, : basis.count]
        if straight not in self._straight_modes:
            self.modes(straight)
        return self._straight_modes[straight]

    def _escape(self, section):
        """Highest effective index of light that can leave the window, along a slab for example."""
        section = self._rects(section)
        if not isinstance(section, PixelSection):
            return self.clad
        eps, found = section.epsilon, [self.clad]
        for edges, lines, span in ((section.y_edges, (eps[0], eps[-1]), self.box[0]),
                                   (section.x_edges, (eps[:, 0], eps[:, -1]), self.box[1])):
            across = section.x_edges if edges is section.y_edges else section.y_edges
            for end, line in zip((across[0], across[-1]), lines):
                if abs(abs(end) - span / 2) < 1e-9:
                    found.append(slab_index(edges, line, self.wavelength))
        return max(found)

    def _signs(self, h):
        ax, ay = self._axes
        x, y = (np.linspace(-b / 2, b / 2, 2 * int(np.ceil(b / 0.08)) + 1) for b in self.box)
        cos_x, sin_x = ax.values(x, False), ax.values(x, True)
        cos_y, sin_y = ay.values(y, False), ay.values(y, True)
        # Fields along the even coordinates, changed back to fields along x and y.
        scale_x, scale_y = ax.density(x)[:, None], ay.density(y)
        split = len(cos_x) * len(sin_y)
        signs = []
        for v in h.T:
            parts = (cos_x.T @ v[:split].reshape(len(cos_x), -1) @ sin_y * scale_y,
                     sin_x.T @ v[split:].reshape(len(sin_x), -1) @ cos_y * scale_x)
            field = max(parts, key=lambda f: np.max(abs(f)))
            signs.append(-1.0 if field.flat[lower_left_lobe(x, y, field)] < 0 else 1.0)
        return np.array(signs)

    def _check(self, s, left, right):
        if not np.isfinite(s).all():
            raise ArithmeticError("Nonfinite vector scattering matrix")
        gain = np.linalg.norm(s, 2) ** 2
        if gain > 1 + self.gain_tol or np.max(abs(s)) > 1 + 1e-8:
            message = (
                f"Guided coefficient gain {gain:.6g} exceeds unity. Refine order, "
                "domain and stretch before interpreting this result."
            )
            if self.strict:
                raise ArithmeticError(message)
            warnings.warn(message, RuntimeWarning, stacklevel=3)
        report = self._power_report(s, left, right)
        if (
            report["aperture_gain"] > 1 + self.gain_tol
            or report["worst_net_outward"] > self.gain_tol
        ):
            message = (
                f"Physical aperture flux exceeds the gain tolerance "
                f"(outgoing ratio {report['aperture_gain']:.6g}, "
                f"net outward {report['worst_net_outward']:.6g}). "
                "Check the port window, harmonic order and stretch."
            )
            if self.strict:
                raise ArithmeticError(message)
            warnings.warn(message, RuntimeWarning, stacklevel=3)
        return report

    def solve(self, widths, lengths, *, waves=True):
        """One more section on each end than interior lengths.

        waves=False skips the fields inside, which is much faster for gratings.
        """
        if len(widths) != len(lengths) + 2:
            raise ValueError("Supply both leads")
        cache = {}
        layers = []
        for section in widths:
            key = section if isinstance(section, CrossSection) else self._rects(section)
            if key not in cache:
                cache[key] = self.modes(key)
            layers.append(cache[key])
        if not layers[0].count or not layers[-1].count:
            raise ValueError("Missing guided lead. Refine the basis or expand the domain")
        solution = cascade(layers, lengths) if waves else scatter(layers, lengths)
        self._check(solution.s, layers[0], layers[-1])
        return solution

    def vjp(self, widths, lengths, seed):
        """Differentiate real(sum(seed*S)) for interior widths and lengths."""
        return self.geometry_vjp(
            widths, lengths, seed, [(j, 0, "width") for j in range(len(lengths))]
        )

    def geometry_vjp(self, sections, lengths, seed, parameters):
        """Gradients for selected (interior slice, rectangle, coordinate) triples.

        Returns gradients in the supplied triple order and all length gradients.
        Coordinates are width, height, x or y. The two external leads are fixed.
        """
        by_layer = [[] for _ in lengths]
        for offset, (index, rect, coordinate) in enumerate(parameters):
            if not isinstance(index, (int, np.integer)) or not 0 <= index < len(lengths):
                raise ValueError("Invalid interior section index")
            by_layer[index].append((offset, (rect, coordinate)))
        dg = np.empty(len(parameters))

        def consume(j, dp_bar, dq_bar):
            for dest, param in by_layer[j]:
                dp, dq = self.operators(sections[j + 1], derivative=param)
                dg[dest] = -0.5 * np.imag(np.sum(dq_bar * dq) + np.sum(dp_bar * dp))

        dl = self._pullback(sections, lengths, seed, consume)
        return dg, dl

    def pixel_vjp(self, sections, lengths, seed):
        """Return interior d/d epsilon matrices and length derivatives.

        Each interior section must be a PixelSection. Shapes can differ.
        The fixed leads may be any supported section type.
        """
        if any(not isinstance(s, PixelSection) for s in sections[1:-1]):
            raise ValueError("Need pixel maps for all interior sections")
        maps = []

        def consume(j, dp_bar, dq_bar):
            maps.append(project(self, sections[j + 1], (dp_bar, dq_bar)))

        dl = self._pullback(sections, lengths, seed, consume)
        return maps, dl

    def _pullback(self, sections, lengths, seed, consume, sol=None, decay=None):
        sol = self.solve(sections, lengths) if sol is None else sol
        seed = np.asarray(seed)
        if seed.shape != sol.s.shape or not np.isfinite(seed).all():
            raise ValueError("Need one finite complex weight for every S entry")
        dl = np.empty(len(lengths))
        for j, ((f, b), layer, l) in enumerate(zip(sol.waves, sol.layers[1:], sol.lengths)):
            # Reciprocity uses the ordinary transpose, including in the
            # stretched domain. The complex seed carries any conjugation.
            ff = (f @ seed) @ f.T + (b @ seed) @ b.T
            fb = (f @ seed) @ b.T + (b @ seed) @ f.T
            e, h = layer.e, layer.h
            same, opp = pair_integrals(layer, l)
            fb_opp = fb * opp
            if self.lossless:
                # Only the real part of each guided propagation constant moves.
                own = np.flatnonzero(((np.arange(len(layer.beta)) < layer.count) & (not layer.leaky)) | ((layer.beta != layer.raw_beta) & (layer.beta.imag == 0)))
                fb_opp[own, own] = 1j * fb_opp[own, own].imag
            dQ = e @ (ff * same + fb_opp) @ e.T
            dP = h @ (fb_opp - ff * same) @ h.T
            consume(j, dP, dQ)
            g = e.T @ h
            if layer.leaky and decay is not None:
                # The decay taken off each guided mode moves with the section too.
                m = np.arange(layer.count)
                decay(j, np.real(g[m, m] * l * np.exp(1j * l * layer.beta[m]) * fb[m, m]))
            dh = (g + g.T) * (layer.beta * np.exp(1j * l * layer.beta))
            dl[j] = -0.5 * np.imag(np.sum(dh * fb))
        return dl

    def periodic(
        self, left_width, right_width, left_length, right_length, count, *, return_report=False
    ):
        """Guided S matrix of count alternating pairs by binary doubling.

        Reference planes are at the entrance of the first left section and
        the exit of the last right section. The leads have matching widths.
        All channels connect internally. Only external ports are truncated.
        Pass return_report=True to return the matrix and guided power diagnostics.
        """
        if not isinstance(count, (int, np.integer)) or count < 1:
            raise ValueError("Expected a positive period count")
        lengths = np.asarray([left_length, right_length])
        if not np.isrealobj(lengths) or not np.all(np.isfinite(lengths) & (lengths >= 0)):
            raise ValueError("Use real nonnegative lengths")
        a, b = self.modes(left_width), self.modes(right_width)
        if not a.count or not b.count:
            raise ValueError("Missing guided lead")
        n = len(a.beta)
        f = interface(a, b)
        # The swapped interface is the same scattering map with the two
        # sides interchanged. Phase dressing costs only two linear scalings.
        r = np.roll(f, (n, n), axis=(0, 1))
        phase = np.exp(1j * np.r_[a.beta * left_length, b.beta * right_length])
        cell = SimpleNamespace(
            left_ports=n, right_ports=n, s_params=(f * phase[:, None] * phase)[None]
        )
        raw, _ = repeat(cell, SimpleNamespace(s_params=r[None]), count)
        ports = np.r_[: a.count, n : n + b.count]
        s = raw[np.ix_(ports, ports)]
        report = self._check(s, a, b)
        return (s, report) if return_report else s

    @cached_property
    def _aperture(self):
        """Exact E,H transverse product metric on the non-stretched rectangle."""
        x, y = self._axes

        def win(a, sine):
            return a.interval(-a.span / 2, a.span / 2, sine)[0]

        return (np.kron(win(x, False), win(y, True)), np.kron(win(x, True), win(y, False)))

    def power_report(self, solution):
        """Diagnostics for the guided traces on the unstretched physical window.

        All returned fluxes use the unhalved E cross H* convention. Exterior
        radiation and evanescent fields are absent. Coherent gain uses the full
        Hermitian metric of each port. Net flux includes forward/backward
        interference of the retained guided waves.
        """
        return self._power_report(solution.s, solution.layers[0], solution.layers[-1])

    def _power_report(self, s, left, right):
        from scipy.linalg import eigvalsh

        def lead(layer):
            model = getattr(layer, "model", None)
            if not isinstance(model, Vector) or replace(model, walls=self.walls) != self:
                raise ValueError("Expected a solution from this Vector instance")
            wx, wy = model._aperture
            w = block_diag(wx, wy)
            e, h = layer.e[:, : layer.count], layer.h[:, : layer.count]
            norm = np.real(np.sum(e.conj() * (w @ e), axis=0))
            ex = e[: len(wx)]
            fraction = np.real(np.sum(ex.conj() * (wx @ ex), axis=0)) / norm
            return e.conj().T @ w @ h, fraction

        a, fa = lead(left)
        b, fb = lead(right)
        M = block_diag(a, b)
        herm = lambda mat: (mat + mat.conj().T) / 2
        gram = herm(M)
        if np.min(np.linalg.eigvalsh(gram)) < 1e-10:
            raise ValueError("Unresolved physical port flux")
        power = gram.diagonal().real
        outgoing = herm(s.conj().T @ gram @ s)
        eye = np.eye(len(s))
        net = herm((s + eye).conj().T @ M @ (s - eye))
        return dict(
            gram=gram,
            ex_fraction=np.r_[fa, fb],
            channel_power=abs(s) ** 2 * power[:, None] / power,
            outgoing_fraction=outgoing.diagonal().real / power,
            net_outward_fraction=net.diagonal().real / power,
            coefficient_gain=float(np.linalg.norm(s, 2) ** 2),
            aperture_gain=float(eigvalsh(outgoing, gram)[-1]),
            worst_net_outward=float(eigvalsh(net, gram)[-1]),
            reciprocity_error=float(np.linalg.norm(s - s.T, np.inf)),
        )

    def guided_betas(self, section, count=1, *, near=None, tol=1e-10):
        """Find a few guided propagation constants near a target effective index.

        ARPACK shift-invert with a dense LU. For fast phase convergence checks
        only. The interface solver still needs the complete basis. By default
        target just above the largest index of the section.
        """
        from scipy.sparse.linalg import eigs, LinearOperator
        from scipy.linalg import lu_factor, lu_solve

        parsed = self._rects(section)
        p, q = self.operators(parsed)
        n = len(p)
        if not isinstance(count, (int, np.integer)) or not 1 <= count < n - 1:
            raise ValueError("Need a positive mode count below the ARPACK limit")
        if near is None:
            peak = (
                np.sqrt(np.max(parsed.epsilon))
                if isinstance(parsed, PixelSection)
                else max(
                    (self.core if r.index is None else r.index for r in parsed), default=self.clad
                )
            )
            near = 1.01 * max(self.clad, peak)
        if not np.isfinite(near) or near <= 0 or not 0 < tol < 1:
            raise ValueError("Expected positive target index and tolerance below one")
        k = 2 * np.pi / self.wavelength
        shift = (k * near) ** 2
        a = (p @ q).astype(complex, copy=False)
        lu = lu_factor(a - shift * np.eye(n))
        inverse = LinearOperator(a.shape, matvec=lambda v: lu_solve(lu, v), dtype=complex)
        vals, vectors = eigs(
            a,
            k=min(n - 2, count + 2),
            sigma=shift,
            OPinv=inverse,
            tol=tol,
            v0=np.random.default_rng(123).normal(size=n),
        )
        beta = np.sqrt(vals)
        guided = np.flatnonzero(
            (beta.real > k * self.clad) & (abs(beta.imag) < self.guided_tol * k)
        )
        if len(guided) < count:
            raise ValueError("Not enough guided modes near target index")
        ids = guided[np.argsort(abs(vals[guided] - shift))[:count]]
        residual = np.linalg.norm(a @ vectors[:, ids] - vectors[:, ids] * vals[ids], axis=0)
        if np.max(residual / abs(vals[ids])) > max(tol * 10, 1.0e-8):
            raise ArithmeticError("Unconverged iterative eigenpair")
        return beta[ids].real if self.lossless else beta[ids]
