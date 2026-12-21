"""CPU contract tests and opt-in tests against Simphony's actual classical API."""

import numpy as np
import pytest
from emepy import EME, Model
from emepy.simphony import sampled_model
from .test_topology import cell


@pytest.mark.fast
def test_detector_laser_order_and_snapshot():
    # Reciprocal matrices in a real basis would hide a swapped index.
    s = np.array([[0, 0.1j, 0.2], [0.3, -0.1, 0.4j], [0.5j, 0.6, 0]])
    net = Model(s, 1, 1.55)
    model = net.to_simphony()
    net.s_params.fill(0)
    assert model()["right0", "left0"] == 0.3
    assert model()["left0", "right0"] == 0.1j
    np.testing.assert_allclose(model(wl=[1.55, 1.55])["right1", "left0"], [0.5j, 0.5j])
    with pytest.raises(ValueError, match="Recompute"):
        model(wl=1.56)


@pytest.mark.fast
def test_sampled_complex_response():
    s = np.array([[[1j]], [[0.5]], [[-0.5j]]])
    model = sampled_model([1.0, 1.5, 2.0], s, ["a"])
    np.testing.assert_allclose(model(wl=[1.75, 1.25])["a", "a"], [0.25 - 0.25j, 0.25 + 0.5j])
    for wl in ([1, 1, 2], [1, 2, 1], [1, np.nan, 2], []):
        with pytest.raises(ValueError):
            sampled_model(wl, s, ["a"])
    with pytest.raises(ValueError):
        sampled_model([1.0], np.eye(2)[None], ["a", "a"])
    with pytest.raises(ValueError):
        sampled_model([1.0], np.eye(2)[None], ["a"])


@pytest.mark.fast
def test_compact_device_keeps_external_modes_and_drive():
    device = EME(cell(unequal=True), num_periods=3)
    monitor = device.add_monitor(components=["Ex"])
    network = device.propagate([], [1j])
    fields = monitor.field.copy()
    model = device.to_simphony()
    np.testing.assert_array_equal(monitor.field, fields)
    pins = [p.name for p in network.pins]
    assert pins == ["left0", "right0", "right1"]
    np.testing.assert_allclose(
        [[model()[o, i] for i in pins] for o in pins], network.s_params[0], atol=1e-11, rtol=0
    )


@pytest.mark.external
def test_classical_sim_and_section_circuit():
    device = EME(cell(unequal=True), num_periods=2)
    s = device.s_parameters()[0]
    for sections in (False, True):
        sim = device.classical_sim(sections=sections)
        sim.add_laser("left0", power=4.0, phase=0.2)
        sim.add_laser("right0", power=0.25, phase=-0.3)
        names = ["left0", "right0", "right1"]
        sim.add_detector(names)
        result = sim.run()
        expected = s @ np.array([2 * np.exp(0.2j), 0.5 * np.exp(-0.3j), 0])
        for name, field in zip(names, expected):
            np.testing.assert_allclose(result.sdict[name], [field], atol=1e-9, rtol=0)
            np.testing.assert_allclose(
                result.detectors[name].power, [abs(field) ** 2], atol=1e-9, rtol=0
            )


@pytest.mark.external
def test_simphony_in_larger_sax_circuit():
    import sax
    from simphony.classical import ClassicalSim

    model = sampled_model(1.55, np.array([[[0, 0.2j], [0.75, 0]]]), ["a", "b"])
    circuit, _ = sax.circuit(
        dict(
            instances={"first": "guide", "second": "guide"},
            connections={"first,b": "second,a"},
            ports={"in": "first,a", "out": "second,b"},
        ),
        models={"guide": model},
        backend="fg",
    )
    sim = ClassicalSim(ckt=circuit, wl=[1.55])
    sim.add_laser("in")
    sim.add_detector("out")
    np.testing.assert_allclose(sim.run().sdict["out"], [0.75**2], atol=1e-10)
    np.testing.assert_allclose(circuit()["in", "out"], [-0.04], atol=1e-10)


@pytest.mark.external
def test_jax_wavelengths():
    import jax
    import jax.numpy as jnp

    model = sampled_model([1.0, 1.5], np.array([[[0.5j]], [[0.25]]]), ["a"])
    actual = jax.jit(model)(wl=jnp.array([1.25, 1.6]))["a", "a"]
    np.testing.assert_allclose(np.asarray(actual)[0], 0.125 + 0.25j)
    assert np.isnan(np.asarray(actual)[1])
