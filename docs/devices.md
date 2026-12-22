# Describing and solving a device

A device is a list of cross-sections along z with a length for each one between the two leads. Dimensions are in micrometers.

```python
from emepy import Block, CrossSection, Device

strip = lambda width: CrossSection.strip(width, 0.22, core=3.48, clad=1.44)
device = Device([strip(0.46), strip(0.54), strip(0.46)], [0.159], wavelength=1.55)

result = device.solve(excitation="te0")
print(result.power("right@0", "left@0"))
print(result.uncertainty, result.converged)
```

`result.s[out, in]` holds complex amplitudes for `result.ports`. Modes carry unit power, so `power` is a fraction of the incident power. `device.data()` and `result.data()` return plain values for JSON, and `Device(**data)` restores the device.

## Cross-sections

A `CrossSection` is a list of blocks over a background index. Later blocks cover earlier ones. `None` leaves a side open, which describes slabs and substrates.

```python
rib = CrossSection(
    [
        Block(x=(None, None), y=(0.0, None), index=1.0),  # air above
        Block(x=(None, None), y=(0.0, 0.09), index=3.48),  # slab
        Block(x=(-0.25, 0.25), y=(0.0, 0.22), index=3.48),  # rib
    ],
    background=1.44,
)
```

Use the higher-index cladding as the background. Materials are lossless and isotropic. Bends are not modeled.

## Choosing a method

| | `method="vector"` (default) | `method="fd_modes"` |
|---|---|---|
| Fields | Complete full-vector basis, open boundaries | A few finite difference modes |
| Light outside those modes | Included | Approximated |
| Accuracy | Refines itself until port powers settle within `tolerance` | Estimates the light it misses. Never reports `converged` |
| Cost | Grows quickly with the width and height of the window | Moderate on wide sections |

For the vector method, `uncertainty` is the largest change in any port power when the basis became finer and the window wider. That is evidence of convergence and not a guaranteed error bound. If it stays above `tolerance`, a warning is raised and `converged` is false.

For the fd_modes method, `uncertainty` estimates the power outside the retained modes. Nothing has been refined to confirm it, so `converged` stays false even when the estimate is small. Compare with the vector method before relying on the result.

`excitation="te0"` skips modes that the fundamental quasi-TE mode cannot couple to in a symmetric device. It is much faster, and ports are then numbered among the remaining modes.

Long gratings are the hardest case. Their stop band moves with the effective index, so check the spectrum as well as one wavelength.

## Using the solver directly

`emepy.Vector` gives control over the basis, window and boundary, and returns all interior waves. `emepy.Strip` is a faster closed-box solver for centered strips. Guided modes of a lossless guide cannot decay. A finite basis gives them a small artificial decay, which `Vector` removes by default and reports as `decay` on each solved layer.
