"""Scattering of many thin slices without solving each for all its modes.

Inside a uniform section the transverse fields obey dE/dz = iPH, dH/dz = iQE.
Taken around the middle of a section of length h, the fields split into an even
and an odd part, which only needs one matrix function, tan(h sqrt(PQ)/2) over
its argument. That takes a few products where a complete set of modes takes
dozens. The result is that of periodic.scatter, for the same slices and basis.

Guided modes are still found, because their propagation constants are
corrected and the convergence checks follow them. Leads and long sections
use all their modes.
"""

from types import SimpleNamespace

import numpy as np
from scipy.linalg import lu_factor, lu_solve, solve

from .spectral import Solution

TERMS = 10  # of the continued fraction. Exact to 1e-10 below 4.5, where nearly all light is
REACH = 12.0  # largest argument, for waves that decay within nanometers
LONG = 1.5  # µm from which all modes are worth it
TURN = 1.3  # largest phase over half a step. The tangent has a pole at 1.57
KEEP = 1.2e9  # bytes of slices to remember for the next solve


def _fraction(terms):
    """Numerator and denominator of tanh(x)/x as polynomials in x², lowest power first."""
    top, bottom = np.array([2.0 * terms + 1]), np.array([1.0])
    for k in range(terms - 1, -1, -1):
        shifted = np.r_[0.0, bottom]
        new = np.zeros(max(len(top), len(shifted)))
        new[: len(top)] += (2 * k + 1) * top
        new[: len(shifted)] += shifted
        top, bottom = new, top
    return bottom / top[0], top / top[0]


BOTTOM, TOP = _fraction(TERMS)


def _polynomial(c, x, x2, x3):
    """Evaluate with as few products as possible, from the powers 1 to 3 of a matrix."""
    out = None
    for i in range(3 * ((len(c) - 1) // 3), -1, -3):
        part = c[i : i + 3]
        block = sum(v * m for v, m in zip(part[1:], (x, x2))) if len(part) > 1 else np.zeros_like(x)
        block = block + 0.0j
        block[np.diag_indices(len(x))] += part[0]
        out = block if out is None else out @ x3 + block
    return out


def _spread(m):
    """Estimate of the largest eigenvalue in size."""
    v = np.random.default_rng(0).normal(size=len(m)) + 0j
    size = 0.0
    for _ in range(12):
        v = m @ (v / np.linalg.norm(v))
        size = max(size, float(np.linalg.norm(v)))
    return 1.1 * size


class _Slice:
    """A uniform section for one mirror symmetry, cut into equal steps short enough for the formulas."""

    def __init__(self, p, q, m, length, modes):
        self.count = max(1, int(np.ceil(np.sqrt(_spread(m)) * length / 2 / REACH)))
        if modes.raw_beta.size:
            self.count = max(self.count, int(np.ceil(np.max(modes.raw_beta.real) * length / 2 / TURN)))
        half = length / self.count / 2
        x = -(half**2) * m
        x2 = x @ x
        x3 = x2 @ x
        t = solve(_polynomial(TOP, x, x2, x3), _polynomial(BOTTOM, x, x2, x3))
        # H1 - H2 = even (E1 + E2), E1 - E2 = odd (H1 + H2).
        self.even, self.odd = -1j * half * (q @ t), -1j * half * (t @ p)
        self.both = self.odd @ self.even
        self.half, self.modes = half, modes

    @property
    def size(self):
        return self.even.nbytes + self.odd.nbytes + self.both.nbytes

    def corrected(self, beta):
        """The same with other propagation constants for the guided modes."""
        e, h = self.modes.e, self.modes.h
        old, new = (-1j * np.tan(b * self.half) for b in (self.modes.raw_beta, beta))
        return (self.even + (h * (new - old)) @ h.T, self.odd + (e * (new - old)) @ e.T,
                self.both + (e * (new**2 - old**2)) @ h.T)


def _through_slice(slab, beta, y, j, w, r):
    """Move H = yE + j and out = wE + r from the end of a slice to its start."""
    even, odd, both = slab.corrected(beta)
    n = len(even)
    for _ in range(slab.count):
        lhs = both + 2 * (odd @ y)
        rhs = -both
        lhs[np.diag_indices(n)] += 1
        rhs[np.diag_indices(n)] += 1
        ahead = solve(lhs, np.hstack((rhs, -2 * (odd @ j))))
        on, extra = ahead[:, :n], ahead[:, n:]
        r = r + w @ extra
        w = w @ on
        j = j + (y + even) @ extra
        y = (y + even) @ on + even
    return y, j, w, r


def _through_modes(e, h, beta, length, y, j, w, r):
    """The same through a section with a complete set of modes."""
    n, phase = len(e), np.exp(1j * beta * length)
    ye = y @ e
    back = solve(h + ye, np.hstack((h - ye, -j)))
    turned, extra = back[:, :n], back[:, n:]
    r = r + w @ (e @ extra)
    ahead = w @ (e + e @ turned) * phase
    turned = turned * phase[:, None] * phase
    extra = extra * phase[:, None]
    # Amplitudes in terms of the electric field at the start.
    lead = lu_factor((e + e @ turned).T)
    y = lu_solve(lead, (h - h @ turned).T).T
    w = lu_solve(lead, ahead.T).T
    lost = e @ extra
    return y, -(h @ extra) - y @ lost, w, r - w @ lost


def _leading(m, top, floor, width=4):
    """All eigenvalues of m whose root is nearly real and above floor, with their vectors.

    A block Krylov space of the inverse finds eigenvalues close to its shift.
    One shift sits just above the largest root, the other just above floor,
    where roots crowd. Blocks also catch equal eigenvalues.
    """
    n = len(m)
    factors = [lu_factor(m - shift**2 * np.eye(n)) for shift in (top, floor + 0.07 * (top - floor))]
    fresh = np.linalg.qr(np.random.default_rng(1).normal(size=(n, min(width, n))) + 0j)[0]
    space, image, latest, settled = fresh, m @ fresh, [fresh, fresh], None
    for depth in range(1, n // (4 * width)):
        new = np.hstack([lu_solve(f, block) for f, block in zip(factors, latest)])
        new /= np.linalg.norm(new, axis=0)
        for _ in range(2):
            new = new - space @ (space.conj().T @ new)
        new = np.linalg.qr(new)[0]
        latest = [new[:, :width], new[:, width:]]
        space, image = np.hstack((space, new)), np.hstack((image, m @ new))
        if depth < 5 or depth % 2 == 0:
            continue
        values, small = np.linalg.eig(space.conj().T @ image)
        roots = np.sqrt(values)
        wanted = (roots.real > floor) & (abs(roots.imag) < 0.05 * floor)
        # All of those, and a few others close to the shifts.
        others = np.flatnonzero(~wanted)
        others = others[np.argsort(np.minimum(abs(roots - top), abs(roots - floor))[others])[:12]]
        pick = np.r_[np.flatnonzero(wanted), others]
        roots, small, wanted = roots[pick], small[:, pick], wanted[pick]
        vectors = space @ small
        wrong = np.linalg.norm(image @ small - vectors * roots**2, axis=0) / floor**2
        if np.all(wrong[wanted] < 1e-8) and np.any(wrong[~wanted] < 1e-2):
            # Others have settled as well, and a second look finds no more.
            if settled == np.count_nonzero(wanted):
                return roots[wanted], vectors[:, wanted]
            settled = np.count_nonzero(wanted)
        else:
            settled = None
    values, vectors = np.linalg.eig(m)
    roots = np.sqrt(values)
    wanted = (roots.real > floor) & (abs(roots.imag) < 0.05 * floor)
    return roots[wanted], vectors[:, wanted]


class _Mixed(Exception):
    """A section lacks a mirror symmetry that the leads have."""


class March:
    """A stack of sections, each with its own model. They may differ in where their basis gathers."""

    def __init__(self, models, sections, lengths):
        self.lengths = np.asarray(lengths, float)
        self.keys = list(zip(models, sections))
        self.known = {}
        for i in (0, -1):
            if self.keys[i] not in self.known:
                self.known[self.keys[i]] = models[i].modes(sections[i])
        self.ends = [self.known[self.keys[i]] for i in (0, -1)]
        if not all(end.count for end in self.ends):
            raise ValueError("Missing guided lead. Refine the basis or expand the domain")
        same = np.array_equal(self.ends[0].rows, self.ends[1].rows)
        try:
            self._prepare(self.ends[0].rows if same else np.zeros(len(self.ends[0].beta), int))
        except _Mixed:
            self._prepare(np.zeros(len(self.ends[0].beta), int))

    def _prepare(self, rows):
        self.rows, self.slices, self.used = rows, {}, 0
        self.known = dict(zip((self.keys[0], self.keys[-1]), self.ends))
        self.parts = [np.flatnonzero(rows == part) for part in range(rows.max() + 1)]
        self.inner = [self._section(i)[0] for i in range(1, len(self.keys) - 1)]
        self.layers = [self.ends[0], *self.inner, self.ends[1]]

    def _section(self, i):
        """Guided modes, and the slice for each mirror symmetry unless all modes are known."""
        model, section = key = self.keys[i]
        length = self.lengths[i - 1]
        if (key, length) in self.slices:
            return self.slices[key, length]
        found, slabs = self.known.get(key), None
        if found is None and length > LONG:
            found = self.known[key] = model.modes(section)
        if found is None or len(found.beta) < len(self.rows):
            p, q = model.operators(section)
            if model != self.keys[0][0]:
                # Each model would keep several full matrices for a next section that never comes.
                model.__dict__.pop("_geometry", None)
            blocks = [(p[np.ix_(part, part)], q[np.ix_(part, part)]) for part in self.parts]
            if len(blocks) > 1 and any(self._mixed(m) for m in (p, q)):
                raise _Mixed
            blocks = [(a, b, a @ b) for a, b in blocks]
            if found is None:
                found = self.known[key] = model.guided(section, q, [m for *_, m in blocks], self.parts)
            slabs = []
            for number, (part, (a, b, m)) in enumerate(zip(self.parts, blocks)):
                own = self._modes(found, number)
                modes = SimpleNamespace(e=found.e[part][:, own], h=found.h[part][:, own], raw_beta=found.raw_beta[own])
                slabs.append(_Slice(a, b, m, length, modes))
        out = found, slabs
        size = sum(s.size for s in slabs) if slabs else 0
        if self.used + size < KEEP:
            self.used += size
            self.slices[key, length] = out
        return out

    def _mixed(self, m):
        off = self.rows[:, None] != self.rows
        return np.max(abs(m[off])) > 1e-10 * np.max(abs(m))

    def forget(self):
        """Free the slices, which take a lot of memory."""
        self.slices, self.used = {}, 0

    def checked(self):
        """The solution, after the same checks as Vector.solve."""
        solution = self.solve()
        solution.march = self
        self.keys[0][0]._check(solution.s, *self.ends)
        return solution

    def solve(self):
        """The matrix between the guided modes of the leads."""
        return Solution(self.vary([[layer.beta for layer in self.layers]])[0], self.layers, self.lengths, None)

    def vary(self, choices):
        """One matrix for each choice of propagation constants, a list with those of every layer.

        Only the guided ones are used. Several choices at once share the work
        on the slices, which may not all fit in memory.
        """
        na, nb = (end.count for end in self.ends)
        sides, states = [], []
        for number, part in enumerate(self.parts):
            pair = []
            for end in self.ends:
                own = self._modes(end, number)
                pair.append((own[own < end.count], end.e[np.ix_(part, own)], end.h[np.ix_(part, own)]))
            sides.append(pair)
            b, eb, hb = pair[1]
            # H = yE + j, and light that leaves on the right is wE + r.
            first = (solve(eb.T, hb.T).T, -2 * hb[:, : len(b)], hb[:, : len(b)].T, -np.eye(len(b), dtype=complex))
            states.append([first] * len(choices))
        here = self.keys[-1][0]
        for i in range(len(self.keys) - 2, -1, -1):
            model = self.keys[i][0]
            if model != here:
                for number, part in enumerate(self.parts):
                    turn = model.turning(here, part)
                    states[number] = [(turn(turn(y).T).T, turn(j), turn(w.T).T, r) for y, j, w, r in states[number]]
                here = model
            if not i or not self.lengths[i - 1]:
                continue
            found, slabs = self._section(i)
            for number, part in enumerate(self.parts):
                own = self._modes(found, number)
                e, h = (found.e[np.ix_(part, own)], found.h[np.ix_(part, own)]) if slabs is None else (None, None)
                for k, betas in enumerate(choices):
                    if slabs is None:
                        beta = np.r_[betas[i][: found.count], found.beta[found.count :]][own]
                        states[number][k] = _through_modes(e, h, beta, self.lengths[i - 1], *states[number][k])
                    else:
                        beta = betas[i][own[own < found.count]]
                        states[number][k] = _through_slice(slabs[number], beta, *states[number][k])
        out = [np.zeros((na + nb, na + nb), complex) for _ in choices]
        for ((a, ea, ha), (b, _, _)), found in zip(sides, states):
            into, ports = ea[:, : len(a)], np.r_[a, na + b]
            for s, (y, j, w, r) in zip(out, found):
                back = solve(ha + y @ ea, np.hstack((ha[:, : len(a)] - y @ into, -j)))
                far = w @ ea @ back
                far[:, : len(a)] += w @ into
                far[:, len(a) :] += r
                s[np.ix_(ports, ports)] = np.vstack((back[: len(a)], far))
        return out

    def _modes(self, layer, number):
        return np.flatnonzero(layer.columns == number) if len(self.parts) > 1 else np.arange(len(layer.beta))
