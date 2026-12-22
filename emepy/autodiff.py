"""JAX functions for EMEPy devices. JAX is imported when a model is built."""

import numpy as np


def _jax():
    import jax
    import jax.numpy as jnp

    if not jax.config.x64_enabled:
        raise RuntimeError("Set JAX_ENABLE_X64=1 before starting Python for EME derivatives")
    return jax, jnp


def _star(xp, a, b, n):
    """One Redheffer product on arrays, with static port dimensions."""
    l = len(a) - n
    rr, ll = a[l:, l:], b[:n, :n]
    rhs = xp.concatenate((a[l:, :l], rr @ b[:n, n:]), axis=1)
    d = xp.eye(n) - rr @ ll
    f = rhs / d if n == 1 else xp.linalg.solve(d, rhs)
    g = ll @ f + xp.pad(b[:n, n:], ((0, 0), (l, 0)))
    return xp.concatenate(
        (
            a[:l, l:] @ g + xp.pad(a[:l, :l], ((0, 0), (0, len(b) - n))),
            b[n:, :n] @ f + xp.pad(b[n:, n:], ((0, 0), (l, 0))),
        ),
        axis=0,
    )


def _repeat(xp, s, n, count):
    out = None
    while count:
        if count & 1:
            out = s if out is None else _star(xp, out, s, n)
        count >>= 1
        if count:
            s = _star(xp, s, s, n)
    return out


def _phase(xp, beta, length):
    t = xp.diag(xp.exp(1j * beta * length))
    z = xp.zeros_like(t)
    return xp.block([[z, t], [t, z]])


def _matrix_dict(s, ports):
    return {(a, b): s[i, j] for i, a in enumerate(ports) for j, b in enumerate(ports)}


def length_model(eme):
    """SAX callable with live shared layer lengths and frozen transverse modes.

    The function has the signature SAX expects of a component. Call it with
    lengths, one per layer of the base period. Buffer modes stay internal.
    Invalid lengths and other wavelengths give NaN.
    """
    _, jnp = _jax()
    eme.s_parameters()
    betas = [np.array(s.beta, copy=True) for s in eme.parts[::2]]
    joins = [np.array(s.s_params[0], copy=True) for s in eme.parts[1::2]]
    count = int(eme.num_periods)
    back = None if count == 1 else np.array(eme.return_join.s_params[0], copy=True)
    nl, nr = eme.network.left_ports, eme.network.right_ports
    ports = [f"left{i}" for i in range(nl)] + [f"right{i}" for i in range(nr)]
    idx = np.r_[:nl, len(betas[0]) + np.arange(nr)]
    default = np.asarray([p.length for p in eme.parts[::2]], float)
    wavelength = float(eme.wavelength)

    def component(wl=wavelength, lengths=default):
        lengths = jnp.asarray(lengths)
        if lengths.shape != default.shape or jnp.iscomplexobj(lengths):
            raise ValueError("Need one real length per layer in the base period")
        cell = _phase(jnp, jnp.asarray(betas[0]), lengths[0])
        for k, junction in enumerate(joins, 1):
            cell = _star(jnp, cell, jnp.asarray(junction), len(betas[k - 1]))
            cell = _star(jnp, cell, _phase(jnp, jnp.asarray(betas[k]), lengths[k]), len(betas[k]))
        if count > 1:
            period = _star(jnp, cell, jnp.asarray(back), len(betas[-1]))
            cell = _star(jnp, _repeat(jnp, period, len(betas[0]), count - 1), cell, len(betas[0]))
        d = _matrix_dict(cell[np.ix_(idx, idx)], ports)
        valid = (jnp.asarray(wl) == wavelength) & jnp.all(jnp.isfinite(lengths) & (lengths >= 0))
        # SAX keys are (input, output).
        return {(b, a): jnp.where(valid, v, jnp.nan + 0j) for (a, b), v in d.items()}

    return component


def scattering_model(build, x, **options):
    """JAX function x -> S for any device parameters. See emepy.gradient.Scattering.

    The solve runs on the CPU through a callback. Reverse mode costs one more
    solve for any number of parameters. Second derivatives are not available.
    """
    from .gradient import Scattering

    jax, jnp = _jax()
    solver = Scattering(build, x, **options)
    size, count = len(solver.names), len(np.asarray(x))
    output = jax.ShapeDtypeStruct((size, size), jnp.complex128)
    slopes = jax.ShapeDtypeStruct((count,), jnp.float64)

    @jax.custom_vjp
    def solve(p):
        return jax.pure_callback(lambda v: np.asarray(solver.s(v), np.complex128), output, p,
                                 vmap_method="sequential")

    def forward(p):
        return solve(p), p

    def backward(p, seed):
        return (jax.pure_callback(lambda v, w: solver.pullback(v, np.asarray(w)), slopes, p, seed,
                                  vmap_method="sequential"),)

    solve.defvjp(forward, backward)

    def model(p):
        p = jnp.asarray(p, dtype=jnp.float64)
        if p.shape != (count,):
            raise ValueError(f"Expected {count} parameters")
        return solve(p)

    model.ports, model.wavelength = solver.names, solver.frame.device.wavelength
    return model


def sax_component(model, x, *, wavelength=None, ports=None):
    """Wrap a function x -> S as a SAX component with a design argument.

    The component is only valid at the wavelength of the model and gives NaN
    at others. Pass wavelength if the model does not carry one.
    """
    known = getattr(model, "wavelength", None)
    wavelength = known if wavelength is None else wavelength
    if wavelength is None or known not in (None, wavelength):
        raise ValueError(f"The model was solved at {known} µm. Give its wavelength")
    _, jnp = _jax()
    default = jnp.asarray(x)
    names = tuple(ports or model.ports)

    def component(wl=wavelength, design=default):
        ok = jnp.asarray(wl) == wavelength
        # SAX keys are (input, output).
        return {(b, a): jnp.where(ok, v, jnp.nan) for (a, b), v in _matrix_dict(model(design), names).items()}

    return component
