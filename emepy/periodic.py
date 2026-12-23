"""Repeated cells: fast scattering by doubling, and Bloch modes."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from scipy.linalg import eig, solve

from .spectral import Solution, aligned, interface


def _split(s, n):
    return s[:n, :n], s[:n, n:], s[n:, :n], s[n:, n:]


def _join(first, second):
    """Connect two blocks with all their internal channels."""
    n = len(first) // 2
    a, b, c, d = _split(first, n)
    e, f, g, h = _split(second, n)
    # Waves between the two, in terms of what enters from outside.
    ahead = solve(np.eye(n) - d @ e, np.hstack((c, d @ f)))
    back = e @ ahead
    back[:, n:] += f
    out = np.vstack((b @ back, g @ ahead))
    out[:n, :n] += a
    out[n:, n:] += h
    return out


def power(cell, count):
    """A chain of equal blocks, by doubling."""
    result = None
    while count:
        if count & 1:
            result = cell if result is None else _join(result, cell)
        count >>= 1
        if count:
            cell = _join(cell, cell)
    return result


def _runs(keys, longest=64):
    """Cut a sequence into (start, period, count). Single items have period and count 1."""
    out, i, total = [], 0, len(keys)
    while i < total:
        best = (1, 1)
        for p in range(1, min(longest, (total - i) // 3) + 1):
            if keys[i] != keys[i + p]:
                continue
            j = i + p
            while j < total and keys[j] == keys[j - p]:
                j += 1
            count = (j - i) // p
            if count >= 3 and p * count > best[0] * best[1]:
                best = (p, count)
        out.append((i, *best))
        i += best[0] * best[1]
    return out


def scatter(layers, lengths):
    """External scattering matrix of a stack, without the waves inside.

    Repeated cells are found and joined by doubling, so 1000 periods cost about
    as much as 20 sections. The matrix is that of spectral.cascade.
    """
    lengths = np.asarray(lengths, float)
    if lengths.shape != (len(layers) - 2,) or not np.all(np.isfinite(lengths) & (lengths >= 0)):
        raise ValueError("Need one finite nonnegative length per interior layer")
    if not layers[0].count or not layers[-1].count:
        raise ValueError("Need two leads with propagating ports")
    n, na, nb = len(layers[0].beta), layers[0].count, layers[-1].count
    if any(len(layer.beta) != n for layer in layers):
        raise ValueError("All layers must share one complete transverse basis")
    # One block is an interface and the uniform section after it.
    keys = [(id(a), id(b), v) for a, b, v in zip(layers, layers[1:], (*lengths, 0.0))]
    runs = _runs(keys)
    s = np.zeros((na + nb, na + nb), complex)
    for parity in _parities(layers):
        # Mirror symmetries that all layers share never mix, so take them one at a time.
        a, b = (np.flatnonzero(_modes(layer, parity) < layer.count) for layer in (layers[0], layers[-1]))
        if len(a) + len(b):
            ports = np.r_[_modes(layers[0], parity)[a], na + _modes(layers[-1], parity)[b]]
            s[np.ix_(ports, ports)] = _scatter(layers, keys, runs, parity, len(a), len(b))
    return Solution(s, layers, lengths, None)


def _parities(layers):
    rows = getattr(layers[0], "rows", None)
    if rows is None or any(getattr(b, "rows", None) is None or not np.array_equal(b.rows, rows) for b in layers):
        return [None]
    return range(int(rows.max()) + 1)


def _modes(layer, parity):
    return np.arange(len(layer.beta)) if parity is None else np.flatnonzero(layer.columns == parity)


def _part(layer, parity):
    if parity is None:
        return layer
    pick = np.ix_(layer.rows == parity, _modes(layer, parity))
    return SimpleNamespace(e=layer.e[pick], h=layer.h[pick])


def _scatter(layers, keys, runs, parity, na, nb):
    """The part of scatter that has one mirror symmetry."""
    n = len(_modes(layers[0], parity))
    kept = {}

    def block(i):
        a, b, length = layers[i], layers[i + 1], keys[i][2]
        if a is b:
            s = np.block([[np.zeros((n, n)), np.eye(n)], [np.eye(n), np.zeros((n, n))]]).astype(complex)
        else:
            for pair, turned in (((id(a), id(b)), False), ((id(b), id(a)), True)):
                if pair in kept:
                    s = np.roll(kept[pair], (n, n), axis=(0, 1)) if turned else kept[pair]
                    break
            else:
                if len(kept) > 8:
                    kept.pop(next(iter(kept)))
                s = kept[id(a), id(b)] = interface(_part(a, parity), _part(aligned(a, b), parity))
        phase = np.r_[np.ones(n), np.exp(1j * b.beta[_modes(b, parity)] * length)]
        return s * phase[:, None] * phase

    # Going left, keep how the part on the right answers: its reflection, what
    # it sends left and right for light from the right port, and what it passes.
    reflect, left, passed, right = np.zeros((n, n), complex), np.eye(n, nb, dtype=complex), np.eye(nb, n, dtype=complex), 0.0
    for start, period, count in reversed(runs):
        element = block(start)
        for j in range(1, period):
            element = _join(element, block(start + j))
        a, b, c, d = _split(power(element, count), n)
        inside = solve(np.eye(n) - d @ reflect, np.hstack((c, d @ left)))
        through, turned = inside[:, :n], inside[:, n:]
        right = right + passed @ turned
        passed = passed @ through
        left = b @ (left + reflect @ turned)
        reflect = a + b @ reflect @ through
    return np.block([[reflect[:na, :na], left[:na]], [passed[:, :na], right]])


@dataclass(frozen=True)
class BlochModes:
    """Waves that repeat from cell to cell up to a factor.

    factors are the change over one period. index is the effective index in the
    first Brillouin zone, from -wavelength/(2 period) to +wavelength/(2 period),
    and loss the power lost per period. guided is the share of each wave in
    the guided modes at the cell boundary.
    """

    factors: np.ndarray
    index: np.ndarray
    loss: np.ndarray
    guided: np.ndarray
    period: float
    wavelength: float


def bloch(s, basis, period, wavelength, count=4):
    """Bloch modes of a cell from its matrix with all internal channels.

    basis holds the modes at both ends of the cell, which must be the same.
    Waves most like the fundamental mode come first.
    """
    n = len(s) // 2
    a, b, c, d = _split(s, n)
    zero, eye = np.zeros((n, n)), np.eye(n)
    # Right going waves multiply by the factor over a cell, left going ones divide.
    factors, waves = eig(np.block([[c, d], [zero, eye]]), np.block([[eye, zero], [a, b]]))
    good = np.isfinite(factors) & (abs(factors) > 1e-12)
    factors, waves = factors[good], waves[:, good]
    # The second half are waves that enter from the right. Move them to the left end.
    ahead, back = waves[:n], waves[n:] / factors
    g = basis.count
    share = np.sum(abs(ahead[:g]) ** 2 + abs(back[:g]) ** 2, axis=0)
    share /= np.sum(abs(ahead) ** 2 + abs(back) ** 2, axis=0)
    # Forward waves decay to the right, or carry power there if they do not.
    flow = np.sum(abs(ahead[:g]) ** 2 - abs(back[:g]) ** 2, axis=0)
    size = abs(factors)
    forward = (size < 1 - 1e-6) | ((size < 1 + 1e-6) & (flow > 0))
    first = abs(ahead[0]) ** 2 + abs(back[0]) ** 2
    first /= np.sum(abs(ahead) ** 2 + abs(back) ** 2, axis=0)
    order = [i for i in np.argsort(-first) if forward[i]][:count]
    phase = np.angle(factors[order])
    return BlochModes(factors[order], phase / (2 * np.pi) * wavelength / period, 1 - np.minimum(size[order], 1.0) ** 2,
                      share[order], period, wavelength)
