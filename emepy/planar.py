"""Planar scalar TE mode expansion with complex-stretched transverse boundaries."""

from dataclasses import dataclass
import numpy as np
from scipy.linalg import eig
from emepy.spectral import cascade, _integrals


@dataclass
class _Basis:
    beta: np.ndarray
    e: np.ndarray
    h: np.ndarray
    count: int
    trace_space: tuple = ()


class Planar:
    """Sampled relative permittivity on a uniform transverse grid.

    The physical grid spans (-extent,extent) with 2*n-1 samples. A cladding
    node on either side joins the physical grid to the complex-stretched
    exterior. Each profile represents one longitudinal section. Only guided
    ports in the fixed leads are exposed. Converge dx, padding and stretch.
    """

    def __init__(
        self,
        n=60,
        extent=1.0,
        *,
        wavelength=1.55,
        clad=1.4440224359379057,
        padding=1.0,
        cells=24,
        stretch=1.0,
    ):
        if any(not isinstance(i, (int, np.integer)) or i < 2 for i in (n, cells)):
            raise ValueError("Need integer n and cells of at least two")
        v = np.asarray([extent, wavelength, clad, padding, stretch])
        if not np.isrealobj(v) or not np.all(np.isfinite(v) & (v > 0)):
            raise ValueError("Expected finite positive dimensions, index and stretch")
        self.trace_space = ("planar", n, extent, wavelength, padding, cells, stretch)
        self.k = 2 * np.pi / wavelength
        self.clad = clad
        self.dx = extent / n
        self.x = np.arange(1 - n, n) * self.dx
        self.cells = cells
        outer = np.full(cells, padding * (1 + 1j * stretch) / cells)
        edge = np.r_[outer, np.full(2 * n, self.dx), outer]
        mass = (edge[:-1] + edge[1:]) / 2
        # Scale the field by sqrt(mass) to get a complex symmetric pencil.
        root = np.sqrt(mass)
        off = 1 / edge[1:-1] / root[1:] / root[:-1]
        self._lap = (
            np.diag(-(1 / edge[1:] + 1 / edge[:-1]) / mass) + np.diag(off, 1) + np.diag(off, -1)
        )

    def modes(self, epsilon):
        """All outgoing discrete modes including those of the absorbing layer."""
        eps = np.asarray(epsilon)
        if (
            eps.shape != self.x.shape
            or not np.isrealobj(eps)
            or not np.all(np.isfinite(eps) & (eps > 0))
        ):
            raise ValueError("Need positive real relative permittivity on the physical grid")
        eps = np.pad(eps.astype(float), self.cells, constant_values=self.clad**2)
        return _outgoing(self._lap + self.k**2 * np.diag(eps), self.k, self.clad, self.trace_space)

    def solve(self, epsilon, lengths):
        """Rows include the left and right leads. Lengths exclude the leads."""
        profiles = np.asarray(epsilon)
        if profiles.shape != (len(lengths) + 2, len(self.x)):
            raise ValueError("Expected a profile per section including both leads")
        unique, inv = np.unique(profiles, axis=0, return_inverse=True)
        layers = [self.modes(p) for p in unique]
        ordered = [layers[j] for j in inv.ravel()]
        if not ordered[0].count or not ordered[-1].count:
            raise ValueError("Both leads must have identifiable guided modes")
        return cascade(ordered, lengths)

    def value_and_grad(self, epsilon, lengths, *, source=0, target=None):
        """Return |S[target,source]|² and d/d epsilon for every interior pixel."""
        sol = self.solve(epsilon, lengths)
        if target is None:
            target = sol.layers[0].count
        if any(
            not isinstance(j, (int, np.integer)) or not 0 <= j < len(sol.s)
            for j in (source, target)
        ):
            raise ValueError("Unknown external port")
        t = sol.s[target, source]
        grad = np.empty((len(lengths), len(self.x)))
        for j, ((f, b), layer, length) in enumerate(zip(sol.waves, sol.layers[1:], lengths)):
            e = layer.e[self.cells : -self.cells]
            same, opp = _integrals(layer.beta, length)
            ff = np.outer(f[:, target], f[:, source]) + np.outer(b[:, target], b[:, source])
            fb = np.outer(f[:, target], b[:, source]) + np.outer(b[:, target], f[:, source])
            # dQ = k diag(d epsilon). Only the diagonal of the integrated
            # outer product contributes, with no conjugation of the fields.
            diag = np.sum((e @ (ff * same + fb * opp)) * e, axis=1)
            grad[j] = (1j * self.k * t.conj() * diag).real
        return float(abs(t) ** 2), grad


def _outgoing(operator, k, clad, trace_space):
    values, e = eig(operator)
    beta = np.sqrt(values)
    if np.min(abs(beta)) < 1e-6 * k:
        raise ValueError("Channel near cutoff")
    guided = (beta.real > k * clad) & (abs(beta.imag) < 0.001)
    beta[(beta.imag < 0) & ~guided] *= -1
    order = np.lexsort((-beta.real, ~guided))
    e, beta = e[:, order], beta[order]
    norm = np.sqrt(np.sum(e * e, axis=0) * beta / k)
    if np.min(abs(norm)) < 1e-7:
        raise ValueError("Defective complex-stretched mode basis")
    e = e / norm
    return _Basis(beta, e, e * (beta / k), int(guided.sum()), trace_space)
