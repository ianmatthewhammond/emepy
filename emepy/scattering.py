"""Power and tangential mode matching on a common transverse mesh.

Two closures treat light outside the retained modes. "dual"
returns most of it to the retained modes. "admittance" terminates the unresolved
electric subspace of each half-space in a positive scalar admittance, which
absorbs it. Neither describes the radiation continuum. See docs/numerics.md.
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
        return np.stack([np.ravel(getattr(m, name)) for m in modes]).T * scale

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


def propagation_gram(gram, modes):
    """Keep only blocks commuting with diagonal propagation.

    Distinct lossless propagation constants are power-orthogonal. Retain the
    measured metric within exactly degenerate subspaces (including arbitrary
    complex rotations). Do not round nearby effective indices into equality.
    """
    neff = np.array([getattr(m, "neff", None) for m in modes])
    return np.where(neff[:, None] == neff[None, :], gram, 0.)


def _halfspace(e, h, modes):
    # The continuum lossless DtN map is Hermitian on propagating modes.
    # Restore that identity with a minimum-norm change confined to span(E).
    d = e.conj().T @ h
    g = propagation_gram(_hermitian(d), modes)
    if np.linalg.eigvalsh(_hermitian(d))[0] <= 1e-10 * np.linalg.norm(d, 2):
        raise ValueError("Dependent, backward or reactive modes. Need a positive-definite flux Gram matrix")
    metric = e.conj().T @ e
    if np.linalg.cond(metric) > 1e10:
        raise ValueError("Dependent electric traces")
    delta = e @ np.linalg.solve(metric, g - d)
    return e, h + delta, g, np.linalg.norm(delta) / np.linalg.norm(h)


def _reference_y(left, right):
    # A raw norm ratio changes when a degenerate basis is reparametrized.
    # Measure both norms with the inverse power metric on each side.
    electric = magnetic = 0.0
    for e, h, gram in (left, right):
        # Compute the whitened trace energies from small Grams, preserving
        # the historical reference exactly for unit orthogonal columns.
        n = len(gram)
        energies = np.linalg.solve(gram, np.hstack((e.conj().T @ e, h.conj().T @ h)))
        electric += np.trace(energies[:, :n]).real
        magnetic += np.trace(energies[:, n:]).real
    return np.sqrt(magnetic / electric)


def reference_admittance(left_modes, right_modes):
    """Reference load for a requested subset, before adding buffer modes."""

    def side(modes):
        e, h = traces(modes)
        return e, h, propagation_gram(_hermitian(e.conj().T @ h), modes)

    return _reference_y(side(left_modes), side(right_modes))


def _admittance(left, right, y, diagnostics=False):
    el, hl, gl, _ = left
    er, hr, gr, _ = right
    gram = block_diag(gl, gr)
    # Y = 2yI + B M B†, with B = [H_L H_R E_L E_R]. Find the
    # common electric trace U = B W by solving in the column space.
    # M⁻¹ is block diagonal, including the two E projector terms.
    b = np.column_stack((hl, hr, el, er))
    inner = b.conj().T @ b
    inverse = block_diag(gram, -(el.conj().T @ el) / y, -(er.conj().T @ er) / y)
    reduced = inner + 2 * y * inverse
    if np.linalg.cond(reduced) > 1e11:
        raise ValueError("Ill-conditioned interface admittance")
    n = len(gram)
    w = np.linalg.solve(reduced, 2 * inverse[:, :n])
    trace = inner @ w
    s = np.linalg.solve(gram, trace[:n]) - np.eye(n)
    if not diagnostics:
        return s
    # Power assigned to each unresolved trace subspace, independently of
    # the power computed from S. Use the small Gram to avoid dense projectors.
    total = w.conj().T @ trace
    loads = []
    for sl in (slice(n, n + len(gl)), slice(n + len(gl), 2 * n)):
        cross = trace[sl]
        projected = cross.conj().T @ np.linalg.solve(inner[sl, sl], cross)
        loads.append(y * _hermitian(total - projected))
    residual = gram - s.conj().T @ gram @ s - sum(loads)
    return s, dict(
        load_gram=np.stack(loads),
        load_balance_error=float(np.linalg.norm(residual) / np.linalg.norm(gram)),
    )


def _overlap_solution(left, right, el, er, method):
    """Two closures based on opposing continuity tests, in flux coordinates."""
    _, hl, gl, _ = left
    _, hr, gr, _ = right
    n, m = len(gl), len(gr)
    a, b = np.linalg.cholesky(gl).conj().T, np.linalg.cholesky(gr).conj().T
    ia = np.linalg.solve(a, np.eye(n))
    ib = np.linalg.solve(b, np.eye(m))
    u = ia.conj().T @ (hl.conj().T @ er) @ ib
    v = ia.conj().T @ (el.conj().T @ hr) @ ib
    if method == "dual":
        # For each choice of test side the two blocks form a unitary
        # reflection 2P-I. Average the two unitaries BEFORE cascading.
        def reflection(columns):
            return 2*columns @ np.linalg.solve(columns.conj().T @ columns, columns.conj().T) - np.eye(n+m)

        s = (reflection(np.vstack((u, np.eye(m)))) + reflection(np.vstack((np.eye(n), v.conj().T)))) / 2
    else:
        p, q = (u+v)/2, (u-v)/2
        system = np.block([[np.eye(n), -q], [q.conj().T, np.eye(m)]])
        rhs = np.block([[np.zeros((n,n)), p], [p.conj().T, np.zeros((m,m))]])
        s = np.linalg.solve(system, rhs)
    return block_diag(ia, ib) @ s @ block_diag(a, b)


def _project(self_term, forward, reverse, rcond):
    """Solve projected continuity for left incidence without assuming unit self overlaps."""
    f = np.linalg.solve(self_term, forward)
    g = np.linalg.solve(self_term.conj().T, reverse.conj().T)
    t = np.linalg.lstsq(f + g, 2 * np.eye(f.shape[0]), rcond=rcond)[0]
    return np.vstack(((f - g) @ t / 2, t))


def junction(left_modes, right_modes, *, method="dual", diagnostics=False, admittance=None, projection_rcond=1e-10):
    """Solve a lossless junction, returning raw S, optionally with matching diagnostics.

    'dual' averages two power-conserving projections. The average can lose power. 'balanced' is an outgoing-wave
    comparison without a passivity guarantee or singular-value edits.
    'projection' is a comparison method and can produce large artificial gain.
    'least_squares' fits both continuity equations on all sampled grid points.
    """
    left_modes, right_modes = list(left_modes), list(right_modes)
    n, m = len(left_modes), len(right_modes)
    if not min(n, m):
        raise ValueError("Need modes on both sides")
    wavelengths = {getattr(mode, "wl", None) for mode in left_modes + right_modes}
    wavelengths.discard(None)
    if len(wavelengths) > 1:
        raise ValueError("Junction requires one wavelength")
    e, h = traces(left_modes + right_modes)
    el, er = e[:, :n], e[:, n:]
    hl, hr = h[:, :n], h[:, n:]
    if method != "projection" or diagnostics:
        l, r = _halfspace(el, hl, left_modes), _halfspace(er, hr, right_modes)
    if admittance is None and method != "admittance" and not diagnostics:
        admittance = 1.0 if method != "least_squares" else None
    if admittance is None:
        admittance = _reference_y((el, hl, l[2]), (er, hr, r[2]))
    if not np.isfinite(admittance) or admittance <= 0:
        raise ValueError("Background admittance must be real and positive")
    sign = np.r_[np.ones(n), -np.ones(m)]
    extra = {}
    if method == "admittance":
        if not diagnostics:
            return _admittance(l, r, admittance)
        s, extra = _admittance(l, r, admittance, diagnostics=True)
    elif method in ("dual", "balanced"):
        s = _overlap_solution(l, r, el, er, method)
    elif method == "projection":
        directed = h.conj().T @ e
        lr, rl = directed[:n, n:], directed[n:, :n]
        forward = _project(directed[:n,:n], lr, rl, projection_rcond)
        reverse = _project(directed[n:,n:], rl, lr, projection_rcond)
        s = np.column_stack((forward, np.roll(reverse, n, axis=0)))
    elif method == "least_squares":
        a = np.vstack((e * sign, h / admittance))
        b = np.vstack((-e * sign, h / admittance))
        s = np.linalg.lstsq(a, b, rcond=1e-10)[0]
    else:
        raise ValueError(f"Unknown junction method {method!r}")
    if not diagnostics:
        return s
    gram = block_diag(l[2], r[2])
    measured = block_diag(_hermitian(el.conj().T @ hl), _hermitian(er.conj().T @ hr))
    cross = (hl.conj().T @ er + el.conj().T @ hr) / 2
    u = np.linalg.cholesky(l[2])
    v = np.linalg.cholesky(r[2])
    overlap = np.linalg.solve(u, cross) @ np.linalg.inv(v.conj().T)
    singular = np.linalg.svd(overlap, compute_uv=False)
    rows, cols = linear_sum_assignment(-np.abs(overlap) ** 2)
    # Relative to the incident trace, before the half-space completion.
    identity = np.eye(len(s))
    # Difference of directed port powers must include forward/backward
    # interference for imperfectly orthogonal sampled traces.
    directed_flux = block_diag(el.conj().T @ hl, er.conj().T @ hr)
    net = _hermitian((s + identity).conj().T @ directed_flux @ (s - identity))
    c = block_diag(el.T @ hl, er.T @ hr)
    fitted = (
        block_diag(el.T @ l[1], er.T @ r[1]) if method in ("admittance", "dual", "balanced") else c
    )
    return s, dict(
        **extra,
        method=method,
        admittance=float(admittance),
        singular=singular,
        matches=list(zip(rows.tolist(), cols.tolist())),
        overlap=overlap,
        rank=int(np.sum(singular > 1e-3 * singular[0])),
        condition=float(singular[0] / singular[-1]) if singular[-1] else np.inf,
        flux_gain=flux_gain(s, measured),
        gram=measured,
        net_outward_fraction=net.diagonal().real / measured.diagonal().real,
        worst_net_outward=float(eigvalsh(net, measured)[-1]),
        propagation_gram=gram,
        propagation_gain=flux_gain(s, gram),
        fitted_reciprocity_error=np.linalg.norm(fitted @ s - s.T @ fitted.T)
        / np.linalg.norm(fitted),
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
