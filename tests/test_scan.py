import numpy as np
import pytest

pytestmark = pytest.mark.external


def test_arrays():
    from emepy.graph import Graph, Operation
    from emepy.autodiff import lower_arrays
    import jax
    import jax.numpy as jnp

    # Vary a one-way phase across a loop and interfere with a second arm.
    body = Graph(dict(a="field", phi="angle"))
    body.output(body.add("out", "advance", "a", "phi"))
    g = Graph(dict(initial="field", theta="angle"))
    loop = g.add("end", "loop", "initial", "theta", body=body, count=32)
    g.output(g.add("power", "combine", loop))
    ops = {
        "advance": Operation(("field", "angle"), "field", lambda a, b: a * jnp.exp(1j * b)),
        "combine": Operation(("field",), "power", lambda z: jnp.abs((1 + z) / 2) ** 2),
    }
    compiled = lower_arrays(Graph.from_json(g.to_json()), ops)
    f = lambda theta: compiled(initial=1.0 + 0j, theta=theta)["power"]
    program = jax.jit(jax.vmap(jax.value_and_grad(f)))
    x = np.array([0.11, 0.23, 0.31])
    assert "stablehlo.while" in program.lower(x).as_text()
    v, d = program(x)
    np.testing.assert_allclose(v, (1 + np.cos(32 * x)) / 2, atol=1e-10)
    np.testing.assert_allclose(d, -16 * np.sin(32 * x), atol=1e-9)
    print("interferometer", v, d, flush=True)


def test_sax_component():
    from emepy.autodiff import sax_component
    import jax
    import jax.numpy as jnp

    def matrix(theta):
        return jnp.array([[0.0, jnp.exp(1j * theta)], [jnp.exp(-1j * theta), 0.0]])

    fn = sax_component(matrix, 0.0, left_ports=1, wavelength=1.55)

    def loss(x):
        return jnp.imag(fn(design=x)["right0", "left0"])

    np.testing.assert_allclose(jax.grad(loss)(0.3), -np.cos(0.3), atol=1e-12)
    assert np.isnan(fn(wl=1.6)["right0", "left0"])


def test_width_callback():
    import jax
    import jax.numpy as jnp
    from emepy.autodiff import vector_model
    from emepy.vector import Vector

    m = Vector(order=(6, 5))
    f = vector_model(m, 0.46, 0.46)

    def objective(w):
        s = f(jnp.array([w]), jnp.array([0.159]))
        return jnp.real(s[1, 0] + 0.2j * s[0, 0])

    def reference(w):
        s = m.solve([0.46, w, 0.46], [0.159]).s
        return np.real(s[1, 0] + 0.2j * s[0, 0])

    grad = jax.grad(objective)(0.54)
    fd = (reference(0.54001) - reference(0.53999)) / 2.0e-5
    print("complex amplitude derivative", grad, fd)
    np.testing.assert_allclose(grad, fd, atol=1e-7)
