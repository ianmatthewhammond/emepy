"""Optional JAX specialization of the single Yee loop in validation/bridge.py.

Homogeneous lossless material. Vary permittivity at fixed vacuum time step.
The launch follows the discrete traveling wave and is differentiated too.
"""

import json

import numpy as np

from bridge import yee_graph, yee_mode


def lower_yee(loop, n, mode, sample):
    """Require the demo graph shape before replacing its loop with scan."""
    import jax
    import jax.numpy as jnp

    if not jax.config.x64_enabled:
        raise RuntimeError("Set JAX_ENABLE_X64=1 for the reference checks")
    if not (0 < mode < n / 2 and 0 <= sample < n):
        raise ValueError("Need a resolvable mode and a valid observation cell")
    if len(loop.nodes) != 1 or loop.nodes[0].op != "loop":
        raise ValueError("Expected the single Yee loop")
    attrs = loop.nodes[0].attrs
    steps = attrs["count"]
    body = attrs["body"]
    if len(body.nodes) != 1 or body.nodes[0].op != "leapfrog":
        raise ValueError("Unknown loop body")
    vacuum = body.nodes[0].attrs["courant"]
    expected, _ = yee_graph(steps, vacuum)
    if loop.to_json() != expected.to_json() or not 0 < vacuum <= 1:
        raise ValueError("Only the periodic vacuum Yee graph is supported")
    theta = 2 * np.pi * mode / n
    x = jnp.arange(n)

    def readout(epsilon):
        valid = (epsilon >= vacuum**2) & jnp.isfinite(epsilon)
        c = vacuum / jnp.sqrt(jnp.where(valid, epsilon, 1.0))
        omega = 2 * jnp.arcsin(c * np.sin(theta / 2))
        e0 = jnp.cos(theta * x)
        h0 = jnp.cos(theta * (x + 0.5) + omega / 2)

        def step(state, _):
            e, h = state
            h = h - c * (jnp.roll(e, -1) - e)
            e = e - c * (h - jnp.roll(h, 1))
            return (e, h), None

        (e, h), _ = jax.lax.scan(step, (e0, h0), xs=None, length=steps)
        return jnp.where(valid, e[sample], jnp.nan)

    return readout


def main():
    import jax
    from emepy.graph import Graph

    count, n, mode, sample, vacuum = 257, 64, 5, 13, 0.75
    graph, _ = yee_graph(count, vacuum)
    fn = lower_yee(Graph.from_json(graph.to_json()), n, mode, sample)
    batch = jax.jit(jax.vmap(jax.value_and_grad(fn)))
    eps = np.array([1.0, 1.5, 2.25, 3.0])
    vals, grads = map(np.asarray, batch(eps))
    for epsilon, value, grad in zip(eps, vals, grads):
        c = vacuum / np.sqrt(epsilon)
        g, ops = yee_graph(count, c)
        host = g.run(ops=ops, initial=yee_mode(n, mode, c))["final"][0, sample]
        theta = 2 * np.pi * mode / n
        u = c * np.sin(theta / 2)
        omega = 2 * np.arcsin(u)
        exact = np.cos(theta * sample - omega * count)
        slope = -u / (epsilon * np.sqrt(1 - u * u)) * count * np.sin(theta * sample - omega * count)
        print(
            json.dumps(
                dict(
                    backend=jax.default_backend(),
                    epsilon=epsilon,
                    steps=count,
                    value=value,
                    host=host,
                    exact=exact,
                    grad=grad,
                    slope=slope,
                )
            ),
            flush=True,
        )
        np.testing.assert_allclose([value, host], [exact, exact], atol=1e-11, rtol=0)
        np.testing.assert_allclose(grad, slope, atol=1e-9, rtol=0)
    assert np.isnan(float(fn(0.25)))


if __name__ == "__main__":
    main()
