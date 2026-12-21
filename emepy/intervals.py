"""Full-domain scalar TE EME for asymmetric unions of dielectric intervals."""

from copy import deepcopy
from functools import lru_cache
import numpy as np
from .element import ElementTE, Experiment, Mesh, _V
from .planar import _outgoing
from .spectral import Solution, cascade


def _matched(layers, lengths):
    """Eliminate a junction and its right-hand load in one linear solve."""
    lengths = np.asarray(lengths, float)
    n = len(layers[0].beta)
    eye = np.eye(n)
    a, b = layers[0].count, layers[-1].count
    incident = np.zeros((n, a + b), complex)
    incident[:a, :a] = np.eye(a)
    delta = np.zeros_like(incident)
    delta[:b, a:] = np.eye(b)
    load = None
    history = []
    for j in reversed(range(len(layers) - 1)):
        u, v = layers[j : j + 2]
        # Both scalar traces use the same modal vectors. Compute their
        # coordinate map with one solve so repeated radiation modes need
        # no assumption of orthogonality. H=E diag(beta/k).
        c = np.linalg.solve(u.e, v.e)
        d = c * (v.beta / u.beta[:, None])
        if max(np.max(abs(c)), np.max(abs(d))) > 1e6:
            return cascade(layers, lengths)
        # b_l = C(c_r+d_r)-a_l, b_l = a_l-D(c_r-d_r)
        # d_r = load c_r + delta, all channels retained.
        mat = c + d
        common = c
        if load is not None:
            common = c + c @ load
            mat = mat + (c - d) @ load
        resp = np.linalg.solve(mat, np.hstack((2 * eye, (d - c) @ delta)))
        reflect = common @ resp[:, :n] - eye
        offset = common @ resp[:, n:] + c @ delta
        if j:
            phase = np.exp(1j * u.beta * lengths[j - 1])[:, None]
            history.append((phase, reflect, offset, resp))
            load = phase * reflect * phase.T
            delta = phase * offset
    left = reflect @ incident + offset
    waves = []
    for phase, reflect, offset, next_resp in reversed(history):
        f = resp[:, :n] @ incident + resp[:, n:]
        incident = phase * f
        waves.append((f, reflect @ incident + offset))
        resp = next_resp
    right = resp[:, :n] @ incident + resp[:, n:]
    return Solution(np.vstack((left[:a], right[:b])), layers, lengths, waves)


def _pairs(beta, dz):
    # Pair integrals of two waves launched from equal or opposite ends.
    # Use one vector exponential with analytic limits at nearby roots.
    z = 1j * beta * dz
    phase = np.exp(z)

    def relative(x, num):
        near = abs(x) < 1.0e-5
        out = np.divide(num, x, out=np.empty_like(x), where=~near)
        t = x[near]
        out[near] = 1 + t * (0.5 + t / 6)
        return out

    same = relative(z[:, None] + z, phase[:, None] * phase - 1)
    diff = z[:, None] - z
    close = abs(diff) < 1.0e-5
    opp = np.divide(phase[:, None] - phase, diff, out=np.empty_like(diff), where=~close)
    i, j = np.nonzero(close)
    t = diff[i, j]
    opp[i, j] = phase[j] * (1 + t * (0.5 + t / 6))
    return same * dz, opp * dz, phase


class IntervalTE:
    """Differentiate TE0 to TE1 transmission for a variable set of rows.

    All lengths and signed transverse coordinates use micrometers. Each
    interior row lists the left and right walls of each dielectric interval
    in strictly increasing order. Lead widths and walls are supplied after
    any fabrication bias. Use one nonnegative longitudinal length per row.
    """

    def __init__(self, spec=Experiment(), mesh=Mesh(12)):
        self.spec = spec
        self.mesh = mesh
        self._te = ElementTE(spec, mesh, even=False)
        self._row = lru_cache(maxsize=32)(self._assemble)
        self._left, self._right = (
            self._te.section("shape", (w,))[0] for w in (spec.left, spec.right)
        )
        if self._left.count < 1 or self._right.count < 2:
            raise ValueError("Need a guided TE0 input and a guided TE1 output")
        self._check_parity(self._left, 0, 1)
        self._check_parity(self._right, 0, 1)
        self._check_parity(self._right, 1, -1)

    def _check_parity(self, lead, index, sign):
        # Undo mass whitening before comparing nodal values by reflection.
        field = self._te.inv.T @ lead.e[:, index]
        start = 3 * self.mesh.cells - 1
        physical = field[start : start + 3 * self.mesh.elements + 1]
        if np.linalg.norm(physical - sign * physical[::-1]) > 1e-6 * np.linalg.norm(physical):
            raise ValueError("Lead mode ordering or parity is unresolved")

    def _wall(self, x):
        """Whitened cubic interpolation vector at an interior coordinate."""
        t = self._te
        j = np.searchsorted(t.edges, x, side="right") - 1
        a, b = t.edges[j : j + 2]
        z = 2 * (x - a) / (b - a) - 1
        i = 3 * (self.mesh.cells + j) - 1
        phi = np.array([1, z, z * z, z * z * z]) @ _V
        return t.inv[:, i : i + 4] @ phi

    def _assemble(self, row):
        te = self._te
        if len(row) % 2 or not np.all(np.diff(row) > 0):
            raise ValueError("Expected strictly increasing pairs of walls")
        contrast = np.zeros_like(te.base)
        derivative = np.empty((len(row), len(te.base)), dtype=te.base.dtype)
        for j, (a, b) in enumerate(zip(row[::2], row[1::2])):
            contrast += te._window(a, b)[0]
            left, right = self._wall(a), self._wall(b)
            derivative[2 * j] = left
            derivative[2 * j + 1] = right
        modes = _outgoing(te.base + te.k**2 * contrast, te.k, self.spec.clad, te.trace_space)
        return modes, derivative

    def _system(self, rows, lengths):
        middle = []
        derivatives = []
        for row in rows:
            r = np.asarray(row)
            if r.ndim != 1 or r.dtype.kind not in "iuf" or not np.isfinite(r).all():
                raise ValueError("Each row must contain finite real coordinates")
            m, d = self._row(tuple(float(x) for x in r))
            middle.append(m)
            derivatives.append(d)
        lengths = np.asarray(lengths)
        if (
            lengths.shape != (len(middle),)
            or lengths.dtype.kind not in "iuf"
            or not np.all(np.isfinite(lengths) & (lengths >= 0))
        ):
            raise ValueError("Supply one finite nonnegative length per row")
        return _matched([self._left, *middle, self._right], lengths), derivatives

    def solve(self, rows, lengths):
        """Scattering solution including all interior waves and guided ports."""
        # A caller may phase-align or inspect mutable mode arrays. Keep
        # those operations isolated from the reference and row caches.
        return deepcopy(self._system(rows, lengths)[0])

    def evaluate(self, rows, lengths):
        """Return T, T0, R, gain, reciprocity, ports and the gradient of T."""
        sol, derivatives = self._system(rows, lengths)
        s = sol.s
        n = self._left.count
        target = n + 1
        t = s[target, 0]
        walls = []
        axial = np.empty(len(lengths))
        for j, ((f, b), m, dz) in enumerate(
            zip(sol.waves, sol.layers[1:-1], sol.lengths, strict=True)
        ):
            same, opp, phase = _pairs(m.beta, dz)
            ff = np.outer(f[:, target], f[:, 0]) + np.outer(b[:, target], b[:, 0])
            fb = np.outer(f[:, target], b[:, 0]) + np.outer(b[:, target], f[:, 0])
            wall = derivatives[j] @ m.e
            pair = np.sum((wall @ (same * ff + opp * fb)) * wall, axis=1)
            g = (1j * self._te.k * self._te.jump * t.conjugate() * pair).real
            g[::2] *= -1
            walls.extend(g)
            # Evaluate the z-invariant reciprocal generator contraction at
            # the left face. Backward waves are launched from the right.
            left = b * phase[:, None]

            def term(x, y):
                return (m.e @ x) @ (m.h @ (m.beta * y)) + (m.h @ x) @ (m.e @ (m.beta * y))

            axial[j] = (
                1j
                * t.conjugate()
                * (term(f[:, target], left[:, 0]) + term(left[:, target], f[:, 0]))
            ).real
        gradient = np.r_[walls, axial]
        if not np.isfinite(gradient).all() or not np.isfinite(s).all():
            raise ArithmeticError("Nonfinite interval solution or derivative")
        return dict(
            T=float(abs(t) ** 2),
            T0=sol.transmission,
            R=sol.reflection,
            gain=float(np.linalg.norm(s, 2) ** 2),
            reciprocity=float(np.max(abs(s - s.T))),
            ports=(n, self._right.count),
            gradient=gradient,
        )
