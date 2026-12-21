"""Time warm and first detector reads with a compiled SAX circuit and fixed FD samples."""
import sys

import jax
import jax.numpy as jnp
import numpy as np
from simphony.classical import ClassicalSim

from emepy.simphony import _circuit, sampled_model
from simphony_bench import measure, report


def compare(path):
    data = np.load(path)
    wl = jnp.asarray([1.55])
    ports = ("left0", "right0")
    cell = list(data["cell"])
    parts = [(s, 1) for s in cell + [data["join"], *cell] * 19]
    compact = sampled_model(1.55, data["expected"][None], ports)
    for label, model in (("compact", compact), ("sections", _circuit(parts, 1.55, ports, "klu"))):
        device = ClassicalSim(ckt=jax.jit(model), wl=wl)
        device.add_laser("left0")
        device.add_detector("right0")

        def read():
            result = device.run()
            np.asarray(result.detectors["right0"].power)
            return np.asarray(result.sdict["right0"])

        times = measure(read, runs=15)
        error = float(abs(read().item() - data["expected"][1, 0]))
        assert error < 1e-9
        report(label, dict(**times, error=error))


if __name__ == "__main__":
    compare(sys.argv[1])
