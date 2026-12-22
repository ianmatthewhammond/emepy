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

Any component whose optical ports all face west or east, with each side's ports at one x position. That includes tapers, ribs, couplers, S-bends with small angles and multimode interferometers. Components with ports in other directions, such as bends and crossings, are rejected.

| Layout feature | Treatment |
|---|---|
| Sloped sidewalls | Stairs with `sidewall_steps` levels |
| Curved or tapered outlines | Uniform slices, halved until powers settle. Slices also end at every corner and turning point |
| Partial etches and slabs | Each level of the stack is extruded on its own |
| Different material below, beside and above | Supported within `clearance` of the waveguide. The highest index becomes the background. Air fills any gap above, with a warning |
| Layers far from the waveguide | Left out beyond `clearance`, with a warning |
| Lossy materials, biased layers | Rejected |

Slicing replaces a slanted wall with steps. This is a poor model for S-bends with large angles, because the wavefront stays perpendicular to x.

## Ports

Results use the modes of each port's own waveguide, numbered from the fundamental, such as `o1@0`. Set `port_modes` to report more than one. That solves for all modes, which is slower than the default for one. A lead with several waveguides is solved as a whole and then changed to the modes of each waveguide. If neighbors still couple at the ports, those modes no longer describe the lead, and the mismatch is added to `uncertainty`.

## Speed

Vertical sidewalls with the same material above and below allow a symmetric basis, which is several times faster. For a quick estimate use `layout.solve("fd_modes", num_modes=4)`. Wide components need more modes there. `uncertainty` estimates how much the missing ones matter, but this method never reports convergence, so check it against the default before relying on it.

Powers settle sooner than phases. `neff_change` in `result.history` shows how much the effective indices still move between refinements.
