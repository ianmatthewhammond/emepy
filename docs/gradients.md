# Gradients and circuits

## Any parameter of a device

Write a function that turns numbers into a device. `power_gradient` returns the power between two ports and its slope for every number.

```python
from emepy import CrossSection, Device
from emepy.gradient import power_gradient

strip = lambda width: CrossSection.strip(width, core=3.48, clad=1.44)

def taper(widths):
    return Device([strip(0.5), *map(strip, widths), strip(1.0)], [0.5] * len(widths))

found = power_gradient(taper, [0.6, 0.7, 0.8, 0.9])
print(found.power, found.slopes)
```

The slopes come from one full-vector solve, however many parameters there are. The parameters may move any wall or length inside the device. The leads, ports and wavelength must stay fixed.

The window is fixed by the first design. Walls can move out by half of `margin`, 0.25 µm by default, before an error asks for a new start. If a design that starts symmetric may lose its symmetry, pass `excitation="all"`.

Resolution is fixed during an optimization, at `density` harmonics per micrometer. Pick a value at which `device.solve()` has converged, and check the final design with `device.solve()` again.

`emepy.gradient.Scattering` differentiates any function of the complex S-matrix through `pullback`. In a solver graph, use the `power_gradient` block. It returns `{"value": ..., "slopes": {...}}`, like `finite_difference_gradient`.

## JAX

`emepy.autodiff.scattering_model(build, x)` wraps the same calculation as a JAX function from parameters to the S-matrix. Start Python with `JAX_ENABLE_X64=1`. The solve runs on the CPU, and only first derivatives in reverse mode are supported.

For an `EME` stack, `eme.to_sax()` returns a pure JAX function of the layer lengths with the modes held fixed.

## Circuits

| Goal | Use |
|---|---|
| SAX dictionary from solved results | `emepy.layout.sdict(results)` |
| SAX component whose design can be differentiated | `emepy.autodiff.sax_component(model, x)` |
| Simphony component at one wavelength | `eme.to_simphony()` |
| Component interpolated between wavelengths | `emepy.simphony.sampled_model(wavelengths, s, ports)` |

Simphony 0.7 pins an older SAX than gplugins needs. Install `emepy[sax]` and `emepy[simphony]` in separate environments.
