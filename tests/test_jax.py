"""Run with pytest -m external and JAX_ENABLE_X64=1."""

import numpy as np
import pytest

from emepy import CrossSection, Device, EME
from test_topology import cell

pytestmark = pytest.mark.external


def test_length_model():
    import jax
    import jax.numpy as jnp

    device = EME(cell(), num_periods=3)
    model = device.to_sax()
    x = jnp.array([layer.length for layer in device.layers])

    def power(p):
        return jnp.abs(model(lengths=p)["left0", "right0"]) ** 2

    value, slope = jax.jit(jax.value_and_grad(power))(x)
    exact = device.network_gradient()
    assert abs(exact.lengths[0]) > 1e-5
    np.testing.assert_allclose(value, exact.value, atol=1e-10)
    np.testing.assert_allclose(slope, exact.lengths, atol=1e-9)
    assert np.isnan(power(-x)) and np.isnan(model(wl=1.3)["left0", "right0"])
    np.testing.assert_allclose(jax.vmap(power)(jnp.stack([x, x])), [value, value], atol=1e-11)


def build(p):
    def strip(w):
        return CrossSection.strip(w, core=3.48, clad=1.44)

    return Device([strip(.5), strip(p[0]), strip(p[1]), strip(.5)], [p[2], .2])


def test_any_device_parameter():
    import jax
    import jax.numpy as jnp
    from emepy.autodiff import scattering_model
    from emepy.gradient import power_gradient

    x = [.62, .7, .15]
    model = scattering_model(build, x, density=4)
    row, column = model.ports.index("right@0"), model.ports.index("left@0")
    value, slope = jax.value_and_grad(lambda p: jnp.abs(model(p)[row, column]) ** 2)(jnp.array(x))
    exact = power_gradient(build, x, density=4)
    np.testing.assert_allclose(value, exact.power, atol=1e-10)
    np.testing.assert_allclose(slope, exact.slopes, atol=1e-9)
    # A phase-sensitive objective needs the complex cotangent to be right.
    def objective(p):
        s = model(p)
        return jnp.real(s[row, column] * jnp.exp(.4j)) + jnp.imag(s[column, column])

    slope = jax.jit(jax.grad(objective))(jnp.array(x))
    h = 1e-5
    fd = [(objective(jnp.array(x) + h * e) - objective(jnp.array(x) - h * e)) / (2 * h) for e in np.eye(3)]
    np.testing.assert_allclose(slope, fd, atol=1e-6)


@pytest.mark.parametrize("backend", ["filipsson_gunnar", "klu"])
def test_gradient_through_a_sax_circuit(backend):
    sax = pytest.importorskip("sax", minversion="0.17")
    import jax
    import jax.numpy as jnp
    from emepy.autodiff import sax_component, scattering_model

    x = jnp.array([.62, .7, .15])
    model = scattering_model(build, x, density=4)
    device = sax_component(model, x)
    with pytest.raises(ValueError, match="solved at 1.55"):
        sax_component(model, x, wavelength=1.31)
    # Two reflecting devices form a cavity, so internal feedback matters.
    netlist = dict(
        instances=dict(first="device", second="device"),
        connections={"first,right_0": "second,left_0"},
        ports={"in": "first,left_0", "out": "second,right_0"},
    )
    names = {p: p.replace("@", "_") for p in model.ports}

    def component(wl=1.55, design=x):
        return {(names[a], names[b]): v for (a, b), v in device(wl, design).items()}

    circuit, _ = sax.circuit(netlist, {"device": component}, backend=backend)

    def power(p):
        return jnp.abs(circuit(first={"design": p}, second={"design": p})["in", "out"]) ** 2

    slope = jax.grad(power)(x)
    h = 1e-5
    fd = [(power(x + h * e) - power(x - h * e)) / (2 * h) for e in np.eye(3)]
    np.testing.assert_allclose(slope, fd, atol=1e-6)


def test_sampled_wavelengths():
    import jax
    import jax.numpy as jnp
    from emepy.simphony import sampled_model

    model = sampled_model([1.0, 1.5], np.array([[[.5j]], [[.25]]]), ["a"])
    values = np.asarray(jax.jit(model)(wl=jnp.array([1.25, 1.6]))["a", "a"])
    np.testing.assert_allclose(values[0], .125 + .25j)
    assert np.isnan(values[1])
