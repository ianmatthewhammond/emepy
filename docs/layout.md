# Solving a gdsfactory component

```python
import gdsfactory as gf
from emepy.layout import from_component, sdict

gf.gpdk.get_generic_pdk().activate()
layout = from_component(gf.components.mmi1x2(), wavelength=1.55, indices={"si": 3.476, "sio2": 1.444})
result = layout.solve(tolerance=0.01)

print(result.power("o2@0", "o1@0"), result.uncertainty)
s = sdict(result)  # SAX dictionary with (input, output) keys
```

Install gdsfactory with `pip install 'emepy[layout]'`. Without `layer_stack` the active PDK's stack is used, and without `indices` its material functions.

## What can be read

Any component whose optical ports all face west or east, with each side's ports at one x position. That includes tapers, ribs, couplers and multimode interferometers.

A single waveguide with two ports can also bend, as in `bend_euler`, `bend_circular` and `bend_s`. It is cut across its middle line. That line is read from the outline, which smooths sudden changes in curvature over about half a micrometer. Give it exactly with `path`:

```python
bend = gf.components.bend_circular(radius=5)
layout = from_component(bend, path=gf.path.arc(radius=5, angle=90))
```

Crossings, ring couplers and other components that combine bends with more than two ports are rejected.

| Layout feature | Treatment |
|---|---|
| Sloped sidewalls | Stairs with `sidewall_steps` levels |
| Curved or tapered outlines | Uniform slices, halved until powers settle. Slices also end at every corner and turning point |
| Partial etches and slabs | Each level of the stack is extruded on its own |
| Different material below, beside and above | Supported within `clearance` of the waveguide. The highest index becomes the background. Air fills any gap above, with a warning |
| Layers far from the waveguide | Left out beyond `clearance`, with a warning |
| Lossy materials, biased layers | Rejected |

Slicing replaces a slanted wall with steps. In a component with more than two ports, S-bends are sliced this way too. That is a poor model for large angles, because the wavefront stays perpendicular to x.

## Ports

Results use the modes of each port's own waveguide, numbered from the fundamental, such as `o1@0`. Set `port_modes` to report more than one. That solves for all modes, which is slower than the default for one. A lead with several waveguides is solved as a whole and then changed to the modes of each waveguide. If neighbors still couple at the ports, those modes no longer describe the lead, and the mismatch is added to `uncertainty`.

## Speed

Vertical sidewalls with the same material above and below allow a symmetric basis, which is several times faster. For a quick estimate use `layout.solve("fd_modes", num_modes=4)`. Wide components need more modes there. `uncertainty` estimates how much the missing ones matter, but this method never reports convergence, so check it against the default before relying on it.

`layout.solve` first chooses the slices at a coarse resolution, where halving them is cheap. In twelve comparisons on tapers and S-bends, halving had at most 1.35 times the effect plus 0.0025 at a fine resolution, and `uncertainty` allows for that. If you pass `densities`, slices are halved at the final resolution instead.

Powers settle sooner than phases. `neff_change` in `result.history` shows how much the effective indices still move between refinements.
