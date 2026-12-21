"""Differentiable field evolution with fixed port bases.

Form a transfer matrix for a *short* distance only, then double and
compose scattering matrices. Interior eigendecompositions are unnecessary.
"""

from types import SimpleNamespace
import numpy as np
from .spectral import interface, validate_space
from .autodiff import _star, _jax


def _loop(xp, steps, body, state):
    if xp is np:
        for i in range(steps):
            state = body(i, state)
        return state
    jax, _ = _jax()
    return jax.lax.fori_loop(0, steps, body, state)


def _step(xp, p, q, length, levels, y):
    # The two amplitudes have E = f + b and H = y (f - b).
    # In these coordinates the generator is [[u,v],[-v,-u]].
    u = (p * y + q / y) / 2
    v = (q / y - p * y) / 2
    z = xp.block([[u, v], [-v, -u]]) * (1j * length / (2**levels))
    norm = xp.max(xp.sum(xp.abs(z), axis=1))
    if xp is np and not (norm <= 0.5 and length >= 0):
        raise ValueError("Invalid length or step too large. Increase levels")
    ident = xp.eye(len(z), dtype=z.dtype)
    # Taylor degree 16 with ||z||inf <= 1/2, before roundoff.
    t = _loop(xp, 16, lambda i, b: ident + (z @ b) / (16 - i), ident)
    n = len(p)
    # [fR,bR] = t [fL,bL]. Eliminate bL, keeping both incident sides.
    r = xp.linalg.solve(t[n:, n:], xp.concatenate((-t[n:, :n], ident[n:, n:]), axis=1))
    s = xp.concatenate((r, t[:n, n:] @ r + xp.pad(t[:n, :n], ((0, 0), (0, n)))), axis=0)
    s = _loop(xp, levels, lambda i, a: _star(xp, a, a, n), s)
    return xp.where((norm <= 0.5) & (length >= 0), s, xp.nan)


def evolution(left, right, *, backend="numpy", levels=12, admittance=1.0):
    """Build S(Ps, Qs, lengths) for a fixed pair of normalized modal leads.

    Ps and Qs have shape (sections, dim, dim), for E'=iPH and H'=iQE.
    levels is static. Increase it when a scaled norm exceeds 1/2.
    """
    if backend not in ("numpy", "jax") or not isinstance(levels, int) or not 0 <= levels <= 30:
        raise ValueError("Use numpy or jax and 0 to 30 doublings")
    n = len(left.beta)
    validate_space(left, right)
    if (
        len(right.beta) != n
        or not left.count
        or not right.count
        or not np.isfinite(admittance)
        or admittance <= 0
    ):
        raise ValueError("Expected compatible leads and positive admittance")
    xp = np if backend == "numpy" else _jax()[1]
    ref = SimpleNamespace(e=np.eye(n), h=np.eye(n) * admittance)
    start = xp.asarray(interface(left, ref), dtype=xp.complex128)
    end = xp.asarray(interface(ref, right), dtype=xp.complex128)
    ports = np.r_[: left.count, n : n + right.count]

    def apply(p, q, lengths):
        p, q, lengths = map(xp.asarray, (p, q, lengths))
        if (
            lengths.ndim != 1
            or p.shape != q.shape
            or p.shape != (len(lengths), n, n)
            or xp.iscomplexobj(lengths)
        ):
            raise ValueError("Expected a P,Q matrix pair per real length")

        def advance(i, s):
            step = _step(xp, p[i], q[i], lengths[i], levels, admittance)
            return _star(xp, s, step, n)

        total = _loop(xp, len(lengths), advance, start) if len(lengths) else start
        return _star(xp, total, end, n)[np.ix_(ports, ports)]

    return apply


def strip_model(strip, left, right, *, backend="jax", levels=12):
    """Return a live map (interior full widths, lengths) -> complex S."""
    from .spectral import Strip

    if type(strip) is not Strip:
        raise TypeError("Use Strip or supply P,Q directly to evolution")
    run = evolution(strip.modes(left), strip.modes(right), backend=backend, levels=levels)
    xp = np if backend == "numpy" else _jax()[1]

    def solve(widths, lengths):
        x = xp.asarray(widths)
        if x.ndim != 1 or not len(x) or xp.iscomplexobj(x):
            raise ValueError("Supply one or more real interior widths")
        if xp is np:
            p, q = map(np.stack, zip(*(strip.operators(w) for w in x)))
        else:
            jax, _ = _jax()
            p, q = jax.vmap(lambda w: strip._operators(w, xp=xp))(x)
        return xp.where(xp.all((x > 0) & (x < strip.box[0])), run(p, q, lengths), xp.nan)

    return solve


def taper_model(strip, shape, *, backend="jax", levels=12):
    """Map flat half-width and z control pairs to a complex scattering matrix."""
    run = strip_model(strip, shape.left, shape.right, backend=backend, levels=levels)
    xp = np if backend == "numpy" else _jax()[1]
    z = xp.linspace(0.0, shape.length, shape.slices + 1)

    def apply(design):
        x = xp.asarray(design)
        if x.ndim != 1 or len(x) % 2 or xp.iscomplexobj(x):
            raise ValueError("Use a flat real sequence of (half-width,z) pairs")
        knot = xp.concatenate((xp.array([0.0]), x[1::2], xp.array([shape.length])))
        w = xp.concatenate((xp.array([shape.left]), 2 * x[::2], xp.array([shape.right])))
        slope = xp.diff(w) / xp.diff(knot)
        # Exact primitive of the piecewise-linear width. C1 at moving knots.
        terms = xp.maximum(z[:, None] - knot[None, :], 0.0) ** 2
        integral = w[0] * z - 0.5 * xp.diff(terms, axis=1) @ slope
        valid = xp.all(xp.diff(knot) > 0) & xp.all((w > 0) & (w < strip.box[0]))
        return xp.where(valid, run(xp.diff(integral) / xp.diff(z), xp.diff(z)), xp.nan)

    return apply


def pixel_model(model, left, right, x_edges, y_edges, *, backend="jax", levels=12):
    """Stage a full-vector open solver on fixed pixel edges.

    Inputs are real permittivities [section,x,y] and lengths [section].
    The port eigensolves are fixed. Interior projection, evolution and
    cascading are array operations that JAX can differentiate directly.
    """
    from .vector_pixels import PixelSection, project

    template = PixelSection(x_edges, y_edges, np.ones((len(x_edges) - 1, len(y_edges) - 1)))
    model._rects(template)
    run = evolution(model.modes(left), model.modes(right), backend=backend, levels=levels)
    xp = np if backend == "numpy" else _jax()[1]

    def material(eps):
        return project(model, template, xp=xp, epsilon=eps)

    def solve(epsilon, lengths):
        data = xp.asarray(epsilon)
        if (
            data.ndim != 3
            or data.shape[1:] != template.epsilon.shape
            or not len(data)
            or xp.iscomplexobj(data)
        ):
            raise ValueError("Need real permittivity maps on the given edges")
        if xp is np:
            if not np.all(np.isfinite(data) & (data > 0)):
                raise ValueError("Invalid permittivity")
            p, q = map(np.stack, zip(*(material(m) for m in data)))
        else:
            p, q = _jax()[0].vmap(material)(data)
        return xp.where(xp.all(xp.isfinite(data) & (data > 0)), run(p, q, lengths), xp.nan)

    return solve


def required_levels(p, q, lengths, *, admittance=1.0):
    """Smallest scaling count satisfying the local bound for supplied samples.

    Call before tracing, using the largest expected lengths. The check only
    covers the provided operators. Keep the runtime finite-output check.
    """
    p, q, l = map(np.asarray, (p, q, lengths))
    if (
        l.ndim != 1
        or p.shape != q.shape
        or p.ndim != 3
        or p.shape[0] != len(l)
        or not len(l)
        or p.shape[1] != p.shape[2]
        or not np.isrealobj(l)
        or not np.all(np.isfinite(l) & (l >= 0))
        or not np.isfinite(admittance)
        or admittance <= 0
    ):
        raise ValueError("Need finite P, Q pairs, nonnegative lengths and positive admittance")
    a = p * admittance
    b = q / admittance
    bound = np.max(np.sum(abs(a + b) + abs(b - a), axis=-1) * l[:, None])
    if not np.isfinite(bound) or bound > 2**30:
        raise ValueError("Use smaller sections or better scaled operators")
    return int(np.ceil(np.log2(max(1.0, bound))))
