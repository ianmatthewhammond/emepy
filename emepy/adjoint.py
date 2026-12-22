"""Discrete derivatives of squared scattering amplitudes for EME networks."""

from dataclasses import dataclass
import numpy as np

from .network import star, solve


def _inputs(a, b, n):
    """Local incidence maps from the two exterior inputs of a star product."""
    left = len(a) - n
    drive = np.eye(left + len(b) - n)
    z = b[:n, :n]
    f = solve(
        np.eye(n) - a[left:, left:] @ z, np.hstack([a[left:, :left], a[left:, left:] @ b[:n, n:]])
    )
    g = z @ f + b[:n, n:] @ drive[left:]
    return np.vstack([drive[:left], g]), np.vstack([f, drive[left:]])


@dataclass
class NetworkGradient:
    """dJ = real(sum(parts[k] * dS_k)) including all uses of each part."""

    value: float
    lengths: np.ndarray
    parts: list
    return_join: np.ndarray | None


def network_gradient(eme, source=0, target=None):
    """Gradient of |S[target,source]|². Port numbers are zero based.

    Includes hidden modes and periodic joins. One derivative per layer in the
    base cell, with all its repetitions varying together. No monitor sources.
    """
    actual = eme.s_parameters()[0]
    nl = eme.network.left_ports
    if target is None:
        target = nl
    if any(
        not isinstance(j, (int, np.integer)) or not 0 <= j < len(actual) for j in (source, target)
    ):
        raise ValueError("Unknown external port")
    if (
        len(eme.parts) != 2 * len(eme.layers) - 1
        or any(len(p.s_params) != 1 for p in eme.parts)
        or any(not hasattr(p, "beta") for p in eme.parts[::2])
        or eme.full_network.left_ports != nl + eme.mode_buffer
    ):
        raise ValueError(
            "Expected one frequency, alternating layers and joins, and trailing buffer modes"
        )
    matrices = [p.s_params[0] for p in eme.parts]
    tape = []

    def connect(i, j, n):
        out = len(matrices)
        matrices.append(star(matrices[i], matrices[j], n))
        tape.append((out, i, j, n))
        return out

    join = None
    if eme.num_periods > 1:
        join = len(matrices)
        matrices.append(eme.return_join.s_params[0])
    cell = 0
    for j, part in enumerate(eme.parts[1:], 1):
        cell = connect(cell, j, part.left_ports)
    out = cell
    if join is not None:
        block = connect(cell, join, eme.parts[-1].right_ports)
        remaining = eme.num_periods - 1
        while remaining:
            if remaining & 1:
                out = connect(block, out, eme.parts[0].left_ports)
            remaining >>= 1
            if remaining:
                block = connect(block, block, eme.parts[0].left_ports)
    port = lambda i: i if i < nl else i + eme.mode_buffer
    row, col = port(target), port(source)
    t = matrices[out][row, col]
    if not np.isclose(t, actual[target, source], rtol=1e-9, atol=1e-11):
        raise ArithmeticError("Reconstructed and public networks disagree")
    bars = [np.zeros_like(m) for m in matrices]
    bars[out][row, col] = 2 * t.conjugate()
    for k, i, j, n in reversed(tape):
        a, b = matrices[i], matrices[j]
        # dS = sum V.T dS_local U. V uses the transposed network.
        u = _inputs(a, b, n)
        v = _inputs(a.T, b.T, n)
        for loc, x, y in zip((i, j), u, v):
            bars[loc] += y @ bars[k] @ x.T
    lengths = [
        np.sum(g * part.s_params[0] * np.tile(1j * part.beta, 2)).real
        for g, part in zip(bars[::2], eme.parts[::2])
    ]
    return NetworkGradient(
        float(abs(t) ** 2),
        np.array(lengths),
        bars[: len(eme.parts)],
        None if join is None else bars[join],
    )
