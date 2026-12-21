"""Run explicitly with JAX_ENABLE_X64=1."""

import numpy as np
import pytest
from emepy.vector import Vector, PixelSection
from emepy.evolution import pixel_model
from emepy.autodiff import vector_model


def _case():
    m = Vector(order=(4, 3), symmetry=False, box=(1.6, 1.4), padding=0.30)
    x, y = [-0.23, 0.0, 0.25], [-0.12, 0.11]
    data = np.array([[[9.0], [11.0]]])
    point = PixelSection(x, y, data[0])
    layers = [0.46, point, 0.54]
    l = np.array([0.18])
    s = m.solve(layers, l).s
    rng = np.random.default_rng(188)
    seed = rng.normal(size=s.shape) + 1j * rng.normal(size=s.shape)
    g, d = m.pixel_vjp(layers, l, seed)
    return m, x, y, data, l, s, seed, np.array(g), d


@pytest.mark.fast
def test_pixel_evolution():
    m, x, y, data, l, s, seed, g, d = _case()
    run = pixel_model(m, 0.46, 0.54, x, y, backend="numpy", levels=10)
    np.testing.assert_allclose(run(data, l), s, atol=1e-8, rtol=0)
    step = 1e-5

    def f(t):
        return np.sum((seed * run(data + t, l + t)).real)

    np.testing.assert_allclose((f(step) - f(-step)) / (2 * step), g.sum() + d.sum(), atol=1e-6)


@pytest.mark.external
@pytest.mark.parametrize("backend", ["host", "array"])
def test_pixels(backend):
    import jax
    import jax.numpy as jnp

    m, x, y, data, l, s, seed, g, d = _case()
    run = (
        vector_model(m, 0.46, 0.54, edges=(x, y))
        if backend == "host"
        else pixel_model(m, 0.46, 0.54, x, y, levels=10)
    )

    def loss(epsilon, length):
        a = run(epsilon, length)
        return jnp.real(jnp.sum(a * seed)), a

    program = jax.jit(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True))
    lowered = program.lower(jnp.asarray(data), jnp.asarray(l))
    print(backend, "staged", len(lowered.as_text()), flush=True)
    (v, a), (ge, gl) = program(data, l)
    print(
        backend,
        "pixel errors",
        np.max(abs(a - s)),
        np.max(abs(ge - g)),
        np.max(abs(gl - d)),
        flush=True,
    )
    np.testing.assert_allclose(a, s, rtol=0, atol=1e-8)
    np.testing.assert_allclose(ge, g, rtol=0, atol=1e-8)
    np.testing.assert_allclose(gl, d, rtol=0, atol=1e-7)


@pytest.mark.external
def test_batched_pixel_check():
    import jax
    import jax.numpy as jnp

    m, x, y, data, l, s, seed, g, d = _case()
    run = pixel_model(m, 0.46, 0.54, x, y, levels=10)

    def loss(epsilon):
        return jnp.real(jnp.sum(run(epsilon, jnp.asarray(l)) * seed))

    batch = jax.jit(jax.vmap(jax.value_and_grad(loss)))
    delta = np.array([[[0.07], [-0.03]]])
    points = np.stack([data, data + delta])
    values, grad = batch(points)
    for val, ge, eps in zip(values, grad, points):
        sections = [0.46, PixelSection(x, y, eps[0]), 0.54]
        expected = np.sum(m.solve(sections, l).s * seed).real
        exact = m.pixel_vjp(sections, l, seed)[0]
        assert np.isfinite(val) and np.isfinite(np.asarray(ge)).all()
        np.testing.assert_allclose(val, expected, atol=1e-8)
        np.testing.assert_allclose(ge, exact, atol=1e-8)
    print("batch check", values, flush=True)
