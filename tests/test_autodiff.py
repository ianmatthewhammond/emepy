import numpy as np
import pytest
from emepy import EME
from .test_topology import cell

pytestmark = pytest.mark.external


@pytest.mark.parametrize("backend", ["jax", "fg"])
def test_length(backend):
    import jax
    import jax.numpy as jnp
    from emepy.autodiff import length_model

    device = EME(cell(), num_periods=3)
    model = length_model(device, backend=backend)
    assert abs(device.network_gradient().lengths[0]) > 1e-5
    x = jnp.array([p.length for p in device.layers])

    def power(p):
        return jnp.abs(model(lengths=p)["right0", "left0"]) ** 2

    val, d = jax.jit(jax.value_and_grad(power))(x)
    print(backend, float(val), d, flush=True)
    g = device.network_gradient()
    np.testing.assert_allclose(val, g.value, atol=1e-10)
    np.testing.assert_allclose(d, g.lengths, atol=1e-9)
    assert np.isnan(power(-x))
    np.testing.assert_allclose(jax.vmap(power)(jnp.stack([x, x])), [val, val], atol=1e-11)


def test_graph():
    import jax
    from emepy.autodiff import lower
    from .test_bridge import bridge

    g = bridge.layer_graph()
    ops = bridge.provider(bridge.Grating(harmonics=2))
    params = dict(left=1.25, right=1.25, width=0.50, length=0.26)
    model = lower(g, example=params, ops=ops)

    def value(x):
        return g.run(ops=ops, **{**params, "length": x})["power"]

    val, d = jax.jit(jax.value_and_grad(lambda x: model(length=x)["power"]))(0.26)
    print("RCWA", val, d, flush=True)
    np.testing.assert_allclose(val, value(0.26), atol=1e-11)
    np.testing.assert_allclose(d, (value(0.260001) - value(0.259999)) / 2e-6, atol=1e-7)


def test_coherent_simphony():
    from simphony.classical import ClassicalSim
    import jax
    import jax.numpy as jnp
    from emepy.autodiff import length_model

    device = EME(cell(unequal=True), num_periods=3)
    c = length_model(device)
    x = jnp.array([p.length for p in device.layers])

    def loss(d):
        s = c(lengths=d)
        return jnp.abs(s["right0", "left0"] + 1j * s["right0", "right0"]) ** 2

    v, g = jax.jit(jax.value_and_grad(loss))(x)

    def direct(p):
        parts = cell(unequal=True)
        for part, l in zip(parts, p):
            part.length = float(l)
        s = EME(parts, num_periods=3).s_parameters()[0]
        return abs(s[1, 0] + 1j * s[1, 1]) ** 2

    h = 1e-6
    d = np.array([0.18, -0.22])
    fd = (direct(np.array(x) + h * d) - direct(np.array(x) - h * d)) / (2 * h)
    run = ClassicalSim(ckt=c, wl=[1.0])
    run.add_laser("left0", power=1.0)
    run.add_laser("right0", power=1.0, phase=np.pi / 2)
    run.add_detector("right0")
    detector = run.run().detectors["right0"].power
    print("two-laser", v, g @ d, fd, detector, flush=True)
    np.testing.assert_allclose(detector, v, atol=1e-10)
    np.testing.assert_allclose(g @ d, fd, atol=1e-7)
