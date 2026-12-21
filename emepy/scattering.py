"""Power and tangential mode matching on a common transverse mesh.

The default closure terminates the unresolved electric subspace of each
half-space in a positive scalar admittance. It is an approximation to the
radiation continuum. See docs/numerics.md for the derivation and limits.
"""
import numpy as np
from scipy.linalg import block_diag, eigvalsh
from scipy.optimize import linear_sum_assignment


def _weights(axis):
    axis = np.asarray(axis)
    d = np.diff(axis.real)
    if len(d) < 1 or np.any(d <= 0) or not np.all(np.isfinite(axis)) or np.any(axis.imag):
        raise ValueError("Need increasing real coordinates without PML")
    return (np.r_[0., d] + np.r_[d, 0.]) / 2


def traces(modes):
    """Return quadrature-weighted columns for E_t and (Hy, -Hx)."""
    if not modes:
        raise ValueError("Empty mode set")
    first = modes[0]
    x, y = first.x, getattr(first, "y", None)
    weights = _weights(x)
    if y is not None:
        weights = np.outer(weights, _weights(y))
    for m in modes:
        if not np.array_equal(m.x, x) or not np.array_equal(getattr(m, "y", None), y):
            raise ValueError("Modes require the same transverse grid")
        if any(np.shape(getattr(m, c)) != weights.shape for c in ("Ex", "Ey", "Hx", "Hy")):
            raise ValueError("Expected field axes (x, y)")
    scale = np.sqrt(weights.ravel())[:, None]

    def columns(name):
        return np.column_stack([np.ravel(getattr(m, name)) for m in modes]) * scale

    e = np.vstack((columns("Ex"), columns("Ey")))
    h = np.vstack((columns("Hy"), -columns("Hx")))
    if not (np.isfinite(e).all() and np.isfinite(h).all()):
        raise ValueError("Nonfinite mode fields")
    return e, h


def _hermitian(a):
    return (a + a.conj().T) / 2


def flux_gram(modes):
    """Power of a superposition with coefficients c is real(c† G c)."""
    e, h = traces(modes)
    return _hermitian(e.conj().T @ h)


def flux_gain(s, gram):
    """Largest outgoing/input flux ratio over coherent incident vectors."""
    return float(eigvalsh(_hermitian(s.conj().T @ gram @ s), gram)[-1])


def _halfspace(e, h):
    # The continuum lossless DtN map is Hermitian on propagating modes.
    # Restore that identity with a minimum-norm change confined to span(E).
    d = e.conj().T @ h
    g = _hermitian(d)
    if np.linalg.eigvalsh(g)[0] <= 1e-10 * np.linalg.norm(d, 2):
        raise ValueError("Dependent, backward or reactive modes. Need a positive-definite flux Gram matrix")
    q, r = np.linalg.qr(e, mode="reduced")
    if np.linalg.cond(r) > 1e10:
        raise ValueError("Dependent electric traces")
    delta = q @ np.linalg.solve(r.conj().T, g - d)
    return q, h + delta, g, np.linalg.norm(delta) / np.linalg.norm(h)


def _admittance(left, right, y):
    ql, hl, gl, dl = left
    qr, hr, gr, dr = right
    h = np.column_stack((hl, hr))
    gram = block_diag(gl, gr)
    # Work only in span(E_L, E_R, H_L, H_R), avoiding a grid-sized dense solve.
    q, _ = np.linalg.qr(np.column_stack((ql, qr, h)), mode="reduced")
    b = q.conj().T @ h
    p = q.conj().T @ np.column_stack((ql, qr))
    dual = np.linalg.solve(gram, b.conj().T)
    ident = np.eye(len(b))
    y_total = b @ dual + y * (2 * ident - p @ p.conj().T)
    if np.linalg.cond(y_total) > 1e12:
        raise ValueError("Ill-conditioned interface admittance")
    s = dual @ np.linalg.solve(y_total, 2 * b) - np.eye(len(gram))
    return s


def _project(el, hl, er, hr):
    """Solve projected continuity for left incidence without assuming unit self overlaps."""
    f = np.linalg.solve(hl.conj().T @ el, hl.conj().T @ er)
    g = np.linalg.solve(el.conj().T @ hl, el.conj().T @ hr)
    t = np.linalg.lstsq(f + g, 2 * np.eye(f.shape[0]), rcond=1e-10)[0]
    return np.vstack(((f - g) @ t / 2, t))


def junction(left_modes, right_modes, *, method="admittance", diagnostics=False, admittance=None):
    """Solve a lossless junction, returning raw S, optionally with matching diagnostics.

    'projection' is a comparison method and can produce large artificial gain.
    'least_squares' fits both continuity equations on all sampled grid points.
    """
    left_modes, right_modes = list(left_modes), list(right_modes)
    n, m = len(left_modes), len(right_modes)
    if not min(n, m):
        raise ValueError("Need modes on both sides")
    e, h = traces(left_modes + right_modes)
    el, er = e[:, :n], e[:, n:]
    hl, hr = h[:, :n], h[:, n:]
    l, r = _halfspace(el, hl), _halfspace(er, hr)
    if admittance is None:
        # Scalar reference independent of permutations and unitary rotations.
        admittance = np.linalg.norm(h) / np.linalg.norm(e)
    if not np.isfinite(admittance) or admittance <= 0:
        raise ValueError("Background admittance must be real and positive")
    sign = np.r_[np.ones(n), -np.ones(m)]
    if method == "admittance":
        s = _admittance(l, r, admittance)
    elif method == "projection":
        reverse = _project(er, hr, el, hl)
        s = np.column_stack((_project(el, hl, er, hr), np.roll(reverse, n, axis=0)))
    elif method == "least_squares":
        a = np.vstack((e * sign, h / admittance))
        b = np.vstack((-e * sign, h / admittance))
        s = np.linalg.lstsq(a, b, rcond=1e-10)[0]
    else:
        raise ValueError(f"Unknown junction method {method!r}")
    if not diagnostics:
        return s
    gram = block_diag(l[2], r[2])
    cross = (hl.conj().T @ er + el.conj().T @ hr) / 2
    u = np.linalg.cholesky(l[2])
    v = np.linalg.cholesky(r[2])
    overlap = np.linalg.solve(u, cross) @ np.linalg.inv(v.conj().T)
    singular = np.linalg.svd(overlap, compute_uv=False)
    rows, cols = linear_sum_assignment(-np.abs(overlap)**2)
    # Relative to the incident trace, before the half-space completion.
    identity = np.eye(len(s))
    c = block_diag(el.T @ hl, er.T @ hr)
    return s, dict(
        method=method, admittance=float(admittance), singular=singular,
        matches=list(zip(rows.tolist(), cols.tolist())), overlap=overlap,
        rank=int(np.sum(singular > 1e-3 * singular[0])),
        condition=float(singular[0] / singular[-1]) if singular[-1] else np.inf,
        flux_gain=flux_gain(s, gram), gram=gram,
        reciprocity_error=np.linalg.norm(c @ s - s.T @ c.T) / np.linalg.norm(c),
        h_adjustment=(l[-1], r[-1]),
        e_residual=np.linalg.norm((e * sign) @ (identity + s), axis=0) / np.linalg.norm(e, axis=0),
        h_residual=np.linalg.norm(h @ (identity - s), axis=0) / np.linalg.norm(h, axis=0),
    )


def unmatched(overlap, left, right, required, threshold=.1, degeneracy=1e-6):
    """Find requested mode families poorly represented by the opposite basis.

    Test the weakest singular direction in a near-degenerate cluster, so a
    unitary rotation inside a cluster cannot turn a missing partner into a hit.
    """
    missing = []
    for side, modes, n, matrix in zip(("left", "right"), (left, right), required,
                                      (overlap, overlap.conj().T)):
        neff = np.asarray([m.neff for m in modes])
        for i in range(n):
            cluster = np.flatnonzero(np.abs(neff - neff[i]) <= degeneracy)
            block = matrix[cluster]
            score = 0. if len(cluster) > matrix.shape[1] else np.linalg.svd(block, compute_uv=False)[-1]
            if score < threshold:
                missing.append((side, i, float(score)))
    return missing
