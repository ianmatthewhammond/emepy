"""Array scattering networks. Outgoing rows, incoming columns, left ports first."""
import numpy as np


def through(n):
    eye = np.eye(n, dtype=complex)
    return np.block([[0 * eye, eye], [eye, 0 * eye]])


def solve(a, b):
    if not np.isfinite(a).all() or np.linalg.cond(a) > 1e12 or np.linalg.norm(a, 2) < 1e-13:
        raise np.linalg.LinAlgError("Ill-conditioned internal connection, check basis and resonances")
    return np.linalg.solve(a, b)


def star(a, b, n_internal):
    """Eliminate the adjacent ports, using one solve for all input columns."""
    a, b = np.asarray(a), np.asarray(b)
    n = n_internal
    if any(s.ndim != 2 or s.shape[0] != s.shape[1] or not 0 < n < len(s) for s in (a, b)):
        raise ValueError("Need square scattering matrices with matching nonempty internal ports")
    l = len(a) - n
    ar, bl = a[l:, l:], b[:n, :n]
    forward = solve(np.eye(n) - ar @ bl, np.hstack((a[l:, :l], ar @ b[:n, n:])))
    backward = bl @ forward
    backward[:, l:] += b[:n, n:]
    out = np.vstack((a[:l, l:] @ backward, b[n:, :n] @ forward))
    out[:l, :l] += a[:l, :l]
    out[l:, l:] += b[n:, n:]
    return out


def repeat(cell, join, count):
    """(cell ⋆ return)^(count−1) ⋆ cell. Return S and actual star count."""
    if count < 1:
        raise ValueError("Positive period count required")
    if count == 1:
        return cell.s_params[0], 0
    n = cell.left_ports
    block = star(cell.s_params[0], join.s_params[0], cell.right_ports)
    products = 1
    result = cell.s_params[0]
    remaining = int(count)-1
    while remaining:
        if remaining & 1:
            result = star(block, result, n)
            products += 1
        remaining >>= 1
        if remaining:
            block = star(block, block, n)
            products += 1
    return result, products
