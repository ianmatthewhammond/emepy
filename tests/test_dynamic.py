import numpy as np
import pytest

pytestmark = pytest.mark.external


def test_live_taper():
    import jax
    import jax.numpy as jnp
    from emepy import Strip, Taper
    from emepy.evolution import taper_model

    model = Strip((3, 2), box=(2.0, 1.6))
    shape = Taper(0.50, 0.76, 1.0, 2)
    x = np.array([0.36, 0.48])
    v, g = shape.value_and_grad(model, x)
    run = taper_model(model, shape, levels=9)
    target = model.modes(0.5).count

    def value(d):
        s = run(d)
        return jnp.abs(s[target, 0]) ** 2, s

    program = jax.jit(jax.value_and_grad(value, has_aux=True))
    ir = program.lower(jnp.array(x)).as_text()
    assert "stablehlo.while" in ir and "xla_python_cpu_callback" not in ir
    print("staged", len(ir), "bytes, loops", ir.count("stablehlo.while"), flush=True)
    (a, s), d = program(jnp.array(x))
    print("taper", a, d, "expected", v, g, flush=True)
    np.testing.assert_allclose(s, model.solve(*shape.sample(x)[:2]).s, atol=1e-8, rtol=0)
    np.testing.assert_allclose(d, g, atol=2e-8, rtol=0)
