# Gratings and other repeated cells

`Device.solve` finds sections that repeat and joins them by doubling. A grating of 1000 periods costs little more than one of ten, and the result is the same to rounding.

```python
from emepy import CrossSection, Device

strip = lambda width: CrossSection.strip(width, core=3.48, clad=1.44)
cell = [strip(0.54), strip(0.46)]
grating = Device([strip(0.46), *cell * 200, strip(0.46)], [0.16, 0.16] * 200)
result = grating.solve(excitation="te0", port_modes=1)
```

A long grating is sensitive to the smallest error in the effective index. `solve` checks that and often reports that it has not converged. See [Devices](devices.md).

## Bloch modes

The waves of an endless grating follow from one cell. They show where the stop band is, and how much each period reflects or radiates, without choosing a length.

In a solver graph, build a cell from `interface` and `propagate`, and pass it to `bloch_modes` with its period:

| Output | Meaning |
|---|---|
| `index` | Effective index, folded into the first Brillouin zone, from minus to plus half the wavelength over the period |
| `loss_per_period` | Power lost per period. It is large in a stop band, and small but not zero where the grating radiates |
| `guided_share` | Share of the wave in guided modes at the edge of the cell |

The cell has to start and end with the same modes. From Python use `emepy.periodic.bloch`.
