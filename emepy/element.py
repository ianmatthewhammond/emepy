"""Scalar TE EME with cubic elements and continuous, sub-element material walls."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.linalg import solve_triangular

from .planar import _outgoing
from .spectral import cascade, _integrals


@dataclass(frozen=True)
class Experiment:
    wavelength: float = 1.55
    left: float = 0.30
    right: float = 0.58
    core: float = 3.47
    clad: float = 1.4440224359379057
    span: float = 0.8

    def __post_init__(self):
        if (
            not all(np.isrealobj(v) and np.isfinite(v) and v > 0 for v in vars(self).values())
            or self.core <= self.clad
        ):
            raise ValueError("Expected positive experiment dimensions and core > clad")


@dataclass(frozen=True)
class Mesh:
    elements: int = 16
    extent: float = 1.0
    padding: float = 1.0
    cells: int = 4
    stretch: float = 1.0

    def __post_init__(self):
        if any(type(i) is not int or i < 2 for i in (self.elements, self.cells)) or not all(
            np.isrealobj(v) and np.isfinite(v) and v > 0
            for v in (self.extent, self.padding, self.stretch)
        ):
            raise ValueError("Expected integer mesh counts and positive domain dimensions")


# Four interpolation points per element. Gauss quadrature integrates products
# of two cubics exactly, also on any subinterval within the element.
_q, _w = np.polynomial.legendre.leggauss(4)
_V = np.linalg.inv(np.vander(np.linspace(-1, 1, 4), increasing=True))
_phi = np.vander(_q, increasing=True) @ _V
_dphi = (np.vander(_q, 3, increasing=True) * np.arange(1, 4)) @ _V[1:]
_mass = _phi.T @ (_w[:, None] * _phi)
_stiff = _dphi.T @ (_w[:, None] * _dphi)


class ElementTE:
    """Shared complex-symmetric transverse pencil. No internal channel truncation."""

    def __init__(self, experiment=Experiment(), mesh=Mesh(), *, even=False):
        self.spec, self.mesh = experiment, mesh
        self.k = 2 * np.pi / experiment.wavelength
        if max(experiment.span, experiment.left, experiment.right) >= 2 * mesh.extent:
            raise ValueError("Material outside the physical domain")
        self.edges = np.linspace(-mesh.extent, mesh.extent, mesh.elements + 1)
        self.even = even
        if even:
            if mesh.elements % 2:
                raise ValueError("Even symmetry needs an even number of elements")
            self.edges = self.edges[mesh.elements // 2 :]
        outer = np.full(mesh.cells, mesh.padding * (1 + 1j * mesh.stretch) / mesh.cells)
        widths = (
            np.r_[np.diff(self.edges), outer] if even else np.r_[outer, np.diff(self.edges), outer]
        )
        n = 3 * len(widths) + 1
        mass = np.zeros((n, n), complex)
        stiff = np.zeros_like(mass)
        for j, h in enumerate(widths):
            s = slice(3 * j, 3 * j + 4)
            mass[s, s] += h / 2 * _mass
            stiff[s, s] += 2 / h * _stiff
        # Dirichlet endpoints except for natural Neumann at the mirror.
        start = 0 if even else 1
        # M = L L^T (transpose, no conjugation).
        m = mass[start:-1, start:-1].copy()
        for j in range(len(m)):
            s = slice(j + 1, j + 4)
            m[j, j] = np.sqrt(m[j, j])
            m[s, j] /= m[j, j]
            m[s, s] -= np.outer(m[s, j], m[s, j])
        self.inv = solve_triangular(m, np.eye(len(m)), lower=True)
        self.base = (self.k * experiment.clad) ** 2 * np.eye(len(m)) - self.inv @ stiff[
            start:-1, start:-1
        ] @ self.inv.T
        self.jump = experiment.core**2 - experiment.clad**2
        self.trace_space = ("cubic_te", experiment.wavelength, mesh, even)
        self.section = lru_cache(maxsize=16)(self._section)
        self.tiles = lru_cache(maxsize=1)(self._tiles)

    def _window(self, a, b):
        if not -self.mesh.extent < a < b < self.mesh.extent:
            raise ValueError("Wall outside the physical domain")
        mat = np.zeros_like(self.inv)
        walls = np.zeros_like(mat)
        for j, (l, r) in enumerate(zip(self.edges, self.edges[1:])):
            u, v = max(l, a), min(r, b)
            if v <= u:
                continue
            t = (u + v - l - r + (v - u) * _q) / (r - l)
            phi = np.vander(t, increasing=True) @ _V
            i = 3 * j if self.even else 3 * (self.mesh.cells + j) - 1
            s = slice(i, i + 4)
            mat[s, s] += (v - u) / 2 * (phi.T @ (_w[:, None] * phi))
            for x, inside in ((a, u == a), (b, v == b)):
                if inside:
                    field = np.vander([(2 * x - l - r) / (r - l)], 4, increasing=True) @ _V
                    walls[s, s] += 0.5 * field.T @ field

        def normalize(z):
            return self.jump * (self.inv @ z @ self.inv.T)

        return normalize(mat), normalize(walls)

    def _tiles(self, count):
        edges = np.linspace(-self.spec.span / 2, self.spec.span / 2, count + 1)
        return np.array([self._window(l, r)[0] for l, r in zip(edges, edges[1:])])

    def _section(self, kind, row):
        if kind == "shape":
            (width,) = row
            contrast, derivative = self._window(-width / 2, width / 2)
            derivative = derivative[None, :, :]
        elif kind == "density":
            if self.even:
                raise ValueError("Independent tile variables require the full domain")
            derivative = self.tiles(len(row))
            contrast = np.einsum("j,jmn->mn", row, derivative)
        else:
            raise ValueError("Unknown section")
        modes = _outgoing(
            self.base + self.k**2 * contrast, self.k, self.spec.clad, self.trace_space
        )
        # A fixed sign convention for symmetric leads. Use center value for
        # even modes and center derivative for odd modes, in physical coordinates.
        if kind == "shape" and modes.count and self.mesh.elements % 2 == 0:
            center = 0 if self.even else 3 * (self.mesh.cells + self.mesh.elements // 2) - 1
            u = self.inv.T[center : center + 4] @ modes.e[:, : modes.count]
            slope = np.array([1, -2, 3]) @ _V[1:] @ u
            anchor = np.where(abs(u[0]) > 1e-7 * np.max(abs(u), axis=0), u[0], slope)
            signs = np.where(anchor.real < 0, -1, 1)
            modes.e[:, : modes.count] *= signs
            modes.h[:, : modes.count] *= signs
        return modes, derivative

    def layers(self, device):
        left, right = (self.section("shape", (w,))[0] for w in (self.spec.left, self.spec.right))
        if not left.count or not right.count:
            raise ValueError("No identifiable guided lead mode")
        middle, derivatives = zip(*(self.section(device.kind, row) for row in device.rows))
        return [left, *middle, right], derivatives

    def solve(self, device):
        return cascade(self.layers(device)[0], device.lengths)

    def pullback(self, solution, derivatives, seed):
        """Gradient of Re sum(seed * S). Lead geometry and lengths are fixed."""
        seed = np.asarray(seed)
        if seed.shape != solution.s.shape or not np.isfinite(seed).all():
            raise ValueError("Need one finite complex seed per scattering coefficient")
        result = []
        for (f, b), layer, dz, der in zip(
            solution.waves, solution.layers[1:-1], solution.lengths, derivatives, strict=True
        ):
            same, opp = _integrals(layer.beta, dz)
            a, c = f @ seed, b @ seed
            kernel = (a @ f.T + c @ b.T) * same + (a @ b.T + c @ f.T) * opp
            fields = layer.e @ kernel @ layer.e.T
            result.extend((0.5j * self.k * np.einsum("mn,jmn->j", fields, der)).real)
        return np.array(result)
