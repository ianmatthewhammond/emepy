"""Experimental full-vector EME for centered, rectangular dielectric strips.

Coordinates are x (width), y (height), z (propagation), with exp(+i beta z).
PEC box, even Ex in both transverse coordinates. All channels in the finite
basis are matched. Converge the box and the two orders together.
"""

from dataclasses import dataclass
import warnings
import numpy as np
from scipy.linalg import block_diag, eig, solve, LinAlgWarning

from .materials import Si, SiO2


def _window(frequency, span, width, sine=False, derivative=False, *, xp=np):
    """Matrix of a centered indicator in orthonormal sine or cosine functions."""
    a = xp.asarray(frequency)[:, None] * width / (2 * np.pi)
    norm = np.sqrt(np.where(frequency == 0, 1.0, 2.0) / span)
    scale = np.outer(norm, norm)
    if derivative:
        wall = (np.sin if sine else np.cos)(frequency * width / 2)
        return scale * np.outer(wall, wall)
    sign = -1 if sine else 1
    return width / 2 * scale * (xp.sinc(a - a.T) + sign * xp.sinc(a + a.T))


@dataclass(frozen=True)
class Strip:
    """Fixed cross-section parameters. Order counts harmonics per axis."""

    order: tuple = (10, 8)
    box: tuple = (2.6, 2.2)
    wavelength: float = 1.55
    height: float = 0.22
    core: float | None = None
    clad: float | None = None

    def __post_init__(self):
        nx, ny = self.order
        if any(not isinstance(n, (int, np.integer)) or n < 2 for n in (nx, ny)):
            raise ValueError("Need integer orders >= 2")
        if self.core is None:
            object.__setattr__(self, "core", float(Si(self.wavelength)))
        if self.clad is None:
            object.__setattr__(self, "clad", float(SiO2(self.wavelength)))
        values = np.array([*self.box, self.wavelength, self.height, self.core, self.clad])
        if (
            len(self.box) != 2
            or not np.isrealobj(values)
            or not np.all(np.isfinite(values) & (values > 0))
            or self.height >= self.box[1]
        ):
            raise ValueError("Need finite positive real parameters and a box taller than the strip")

    def operators(self, width, *, derivative=False):
        """Return symmetric P,Q in E'=i P H, H'=i Q E for H=(Hy,-Hx)."""
        if not np.isrealobj(width) or not 0 < width < self.box[0]:
            raise ValueError("Width must be inside the box")
        return self._operators(width, derivative=derivative, xp=np)

    def _operators(self, width, *, derivative=False, xp):
        # xp lets XLA trace the very same material integrals and inverses.
        nx, ny = self.order
        x, y = self.box
        k = 2 * np.pi / self.wavelength
        base = self.clad**2
        jump = 1 / self.core**2 - 1 / base
        a = 2 * np.pi * np.arange(nx) / x
        b = 2 * np.pi * (np.arange(ny) + 0.5) / y
        cx = _window(a, x, width, xp=xp)
        sx = _window(a[1:], x, width, True, xp=xp)
        cy = _window(b, y, self.height)
        sy = _window(b, y, self.height, True)

        # Normal electric component uses the inverse rule at each pair of walls.
        def normal(window):
            eye = np.eye(len(window))
            return xp.linalg.solve(eye / base + jump * window, eye) - base * eye

        if derivative:
            dc = _window(a, x, width, derivative=True)
            ds = _window(a[1:], x, width, True, True)
            ix = normal(cx) + base * np.eye(nx)
            deps = block_diag(np.kron(-jump * ix @ dc @ ix, cy), np.kron(ds, normal(sy)))
        ex = xp.kron(normal(cx), xp.asarray(cy))
        ey = xp.kron(sx, normal(sy))
        zeros = xp.zeros((len(ex), len(ey)))
        eps = xp.block([[ex, zeros], [zeros.T, ey]])
        n = nx * ny
        dim = 2 * n - ny
        eps += base * np.eye(dim)
        # Ez is tangential at each dielectric wall. Project epsilon
        # before eliminating Ez so that its continuity is respected.
        contrast = self.core**2 - base
        inv_z = xp.linalg.inv(base * np.eye(n - ny) + contrast * xp.kron(sx, xp.asarray(cy)))
        kx = np.repeat(a, ny)
        ky = np.tile(b, nx)
        curl = np.hstack([np.diag(ky), np.diag(kx)[:, ny:]])
        grad = np.vstack([np.diag(kx)[:, ny:], -np.diag(ky[ny:])])
        if derivative:
            return contrast * grad @ inv_z @ np.kron(ds, cy) @ inv_z @ grad.T / k, k * deps
        return k * np.eye(dim) - grad @ inv_z @ grad.T / k, k * eps - curl.T @ curl / k

    def modes(self, width):
        tag = ("strip", tuple(self.order), tuple(self.box), self.wavelength)
        return modes(*self.operators(width), trace_space=tag)

    def solve(self, widths, lengths):
        """Widths include both semi-infinite leads. Lengths are interior only."""
        widths = np.asarray(widths)
        if widths.ndim != 1 or len(widths) != len(lengths) + 2:
            raise ValueError("Supply one width per layer including two leads")
        basis = {w: self.modes(w) for w in np.unique(widths)}
        return cascade([basis[w] for w in widths], lengths)


@dataclass(frozen=True)
class Modes:
    beta: np.ndarray
    e: np.ndarray
    h: np.ndarray
    trace_space: tuple | None = None

    @property
    def count(self):
        return int(np.count_nonzero(self.beta.imag == 0))


def modes(p, q, *, trace_space=None):
    """Outgoing square roots, unit-power traveling columns and finite reactive columns."""
    values, e = eig(p @ q)
    if np.min(abs(values)) <= 1e-9 * np.max(abs(values)):
        raise ValueError("Channel at cutoff. Change box size or wavelength")
    # Real arithmetic can split a positive multiple root into a tiny
    # conjugate pair. Recover its real invariant plane before normalization.
    near = (values.real > 0) & (values.imag > 0) & (values.imag <= 1e-11 * values.real)
    for j in np.flatnonzero(near):
        if j + 1 >= len(values) or values[j + 1] != values[j].conjugate():
            raise ValueError("Unresolved real modal cluster")
        e[:, j], e[:, j + 1] = e[:, j].real.copy(), e[:, j].imag.copy()
        values[j : j + 2] = values[j].real
    beta = np.sqrt(values.astype(complex))
    beta[beta.imag < 0] *= -1
    idx = np.lexsort((-beta.real, beta.imag))
    beta, e = beta[idx], e[:, idx].astype(complex)
    h = (q @ e) / beta
    active = np.flatnonzero(beta.imag == 0)
    for j in active:
        # A repeated eigenvalue can have a nonorthogonal basis.
        for i in np.flatnonzero(abs(beta[:j] - beta[j]) < 1e-10 * abs(beta[j])):
            coeff = e[:, i].conj() @ h[:, j]
            e[:, j] -= coeff * e[:, i]
            h[:, j] -= coeff * h[:, i]
        flux = (e[:, j].conj() @ h[:, j]).real
        if flux <= 1e-12:
            raise ValueError("Singular or backward propagating channel")
        s = np.sign(e[np.argmax(abs(e[:, j])), j].real) / np.sqrt(flux)
        e[:, j] *= s
        h[:, j] *= s
    gram = e[:, active].T @ h[:, active]
    if len(active) and np.linalg.norm(gram - np.eye(len(active)), ord=np.inf) > 1e-7:
        raise ValueError("Propagating basis failed power orthogonality. Change the box or order")
    return Modes(beta, e, h, trace_space)


def validate_space(left, right):
    """Reject traces in known, different transverse coordinates or wavelengths."""
    a, b = (getattr(layer, "trace_space", None) for layer in (left, right))
    if a is not None and b is not None and a != b:
        raise ValueError("Incompatible trace spaces. Match transverse basis, grid and wavelength")
    n = len(left.e)
    if not n or any(np.shape(m) != (n, n) for m in (left.e, left.h, right.e, right.h)):
        raise ValueError("Require square complete traces with equal dimensions")


def _coupled_interface(l, r):
    # Balance the two continuity equations and modal units independently.
    # This route also works when a separate E or H elimination is singular.
    e = np.hstack((l.e, -r.e))
    h = np.hstack((l.h, r.h))
    et, ht = np.max(abs(e)), np.max(abs(h))
    if not (et > 0 and ht > 0):
        raise ValueError("Missing tangential trace")
    e, h = e / et, h / ht
    scale = np.maximum(np.max(abs(e), axis=0), np.max(abs(h), axis=0))
    if np.any(scale == 0):
        raise ValueError("Empty modal trace")
    lhs = np.vstack((e, h)) / scale
    rhs = lhs.copy()
    rhs[: len(e)] *= -1
    return solve(lhs, rhs) * scale / scale[:, None]


def aligned(l, r):
    """The layer r in the basis of l, if they differ only in where they gather it."""
    a, b = getattr(l, "model", None), getattr(r, "model", None)
    if a is None or b is None or a == b or l.trace_space[:-1] != r.trace_space[:-1]:
        return r
    return a.express(r)


def interface(l, r):
    """Simultaneous continuity of both tangential traces, all retained channels."""
    r = aligned(l, r)
    validate_space(l, r)
    # a_l+b_l = C (b_r+a_r), a_l-b_l = D (b_r-a_r). Avoid cancellation
    # if one of the separate inversions magnifies the traces excessively.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", LinAlgWarning)
            c = solve(l.e, r.e)
            d = solve(l.h, r.h)
            for a, b, x in ((l.e, r.e, c), (l.h, r.h, d)):
                if np.max(abs(x)) * np.max(abs(a)) > 1e6 * np.max(abs(b)):
                    raise LinAlgWarning("Ill-conditioned separate trace elimination")
            n = len(c)
            eye = np.eye(n)
            t = solve(c + d, np.hstack([2 * eye, d - c]))
    except (np.linalg.LinAlgError, LinAlgWarning):
        return _coupled_interface(l, r)
    return np.vstack((c @ t + np.hstack([-eye, c]), t))


@dataclass
class Solution:
    """External propagating S and interior amplitudes at their launch planes."""

    s: np.ndarray
    layers: list
    lengths: np.ndarray
    waves: list

    @property
    def transmission(self):
        return float(abs(self.s[self.layers[0].count, 0]) ** 2)

    @property
    def reflection(self):
        return float(abs(self.s[0, 0]) ** 2)


def cascade(layers, lengths):
    """Eliminate right loads, then reconstruct the interior for every open port."""
    lengths = np.asarray(lengths)
    if (
        lengths.shape != (len(layers) - 2,)
        or not np.isrealobj(lengths)
        or not np.all(np.isfinite(lengths) & (lengths >= 0))
    ):
        raise ValueError("Need one finite nonnegative length per interior layer")
    if len(layers) < 2 or not layers[0].count or not layers[-1].count:
        raise ValueError("Need two leads with propagating ports")
    n = len(layers[0].beta)
    if any(len(layer.beta) != n for layer in layers):
        raise ValueError("All layers must share one complete transverse basis")
    na, nb = layers[0].count, layers[-1].count
    drive = np.eye(na + nb, dtype=complex)
    a = np.eye(n, na) @ drive[:na]
    source = np.eye(n, nb) @ drive[na:]
    load = np.zeros((n, n), complex)
    history = []
    # Repeated sections often reuse the identical mode objects. Retain one
    # interface at a time, since each contains four dense mode blocks.
    previous = None
    for i in reversed(range(len(layers) - 1)):
        l, r = layers[i : i + 2]
        if previous is not None and previous[0] is r and previous[1] is l:
            s = np.roll(previous[2], (n, n), axis=(0, 1))
        else:
            s = interface(l, r)
        previous = (l, r, s)
        # Incoming from right = load @ outgoing to right + source.
        resp = solve(np.eye(n) - s[n:, n:] @ load, np.hstack((s[n:, :n], s[n:, n:] @ source)))
        reflection = s[:n, :n] + s[:n, n:] @ load @ resp[:, :n]
        offset = s[:n, n:] @ (source + load @ resp[:, n:])
        if i:
            phase = np.exp(1j * l.beta * lengths[i - 1])[:, None]
            history.append((phase, reflection, offset, resp))
            load = phase * reflection * phase.T
            source = phase * offset
    left = reflection @ a + offset
    waves = []
    for phase, reflection, offset, next_resp in reversed(history):
        f = resp[:, :n] @ a + resp[:, n:]
        a = phase * f
        waves.append((f, reflection @ a + offset))
        resp = next_resp
    right = resp[:, :n] @ a + resp[:, n:]
    return Solution(np.vstack([left[:na], right[:nb]]), layers, lengths, waves)


def _exprel(z):
    """(exp(z)-1)/z, continuous through repeated propagation constants."""
    return np.divide(np.expm1(z), z, out=np.ones_like(z), where=z != 0)


def _integrals(beta, length):
    """Pair integrals for two waves launched from the same or opposite ends."""
    z = 1j * beta * length
    same = length * _exprel(z[:, None] + z)
    diff = z[:, None] - z
    # Factor out the slower decay. Avoid growing exponentials at any length.
    opp = (
        length
        * np.exp(np.where(diff.real > 0, z[:, None], z))
        * _exprel(np.where(diff.real > 0, -diff, diff))
    )
    return same, opp


def pair_integrals(layer, length):
    """As _integrals, for layers that propagate with a corrected beta.

    Modes change with geometry at a rate set by the solved eigenvalues, while
    the phases use the corrected ones. The two agree when nothing was corrected.
    """
    raw = getattr(layer, "raw_beta", layer.beta)
    if np.array_equal(raw, layer.beta):
        return _integrals(layer.beta, length)
    same, opp = _integrals(layer.beta, length)
    ratio = (layer.beta[:, None] + layer.beta) / (raw[:, None] + raw)
    same = same * ratio
    gap, moved = raw[:, None] - raw, layer.beta[:, None] - layer.beta
    # Guided pairs with equal eigenvalues keep the limit of the integral.
    distinct = abs(gap) > 1e-9 * np.max(abs(raw))
    opp = opp * np.divide(moved, gap, out=np.ones_like(gap), where=distinct)
    return same, opp


@dataclass
class Sensitivity:
    """Fixed exterior leads. Gradients are indexed by the interior layers."""

    value: float
    widths: np.ndarray
    lengths: np.ndarray


def sensitivity(model, widths, lengths, *, source=0, target=None):
    """Discrete reciprocity adjoint of |S[target,source]|².

    No eigenvector derivatives or perturbed solves. The launch from the
    detector uses the same reciprocal model and the transpose bilinear form.
    """
    sol = model.solve(widths, lengths)
    if target is None:
        target = sol.layers[0].count
    if any(
        not isinstance(j, (int, np.integer)) or not 0 <= j < len(sol.s) for j in (source, target)
    ):
        raise ValueError("Unknown external port")
    t = sol.s[target, source]
    gw, gl = np.zeros((2, len(lengths)))
    for j, ((f, b), layer, w, l) in enumerate(
        zip(sol.waves, sol.layers[1:], widths[1:-1], lengths)
    ):
        e, h = layer.e, layer.h
        dp, dq = model.operators(w, derivative=True)
        if dp.shape != e.shape or dq.shape != e.shape:
            raise ValueError("Mode and derivative dimensions differ")
        a = e.T @ dq @ e
        c = h.T @ dp @ h
        same, opp = pair_integrals(layer, l)
        # Electric traces add in the two directions. Magnetic traces subtract.
        ff = np.outer(f[:, target], f[:, source]) + np.outer(b[:, target], b[:, source])
        fb = np.outer(f[:, target], b[:, source]) + np.outer(b[:, target], f[:, source])
        shift = a + c
        if not np.array_equal(getattr(layer, "raw_beta", layer.beta), layer.beta):
            own = np.arange(layer.count)
            shift[own, own] = shift[own, own].real
        integral = np.sum((a - c) * same * ff + shift * opp * fb)
        gw[j] = (1j * t.conj() * integral).real
        # The generator contraction is constant along a uniform section.
        # Q E = H beta and P H = E beta, including degeneracies.
        phase = np.exp(1j * layer.beta * l)
        left = b * phase[:, None]

        def term(x, y):
            return (e @ x) @ (h @ (layer.beta * y)) + (h @ x) @ (e @ (layer.beta * y))

        gl[j] = (
            1j
            * t.conj()
            * (term(f[:, target], left[:, source]) + term(left[:, target], f[:, source]))
        ).real
    return Sensitivity(float(abs(t) ** 2), gw, gl)
