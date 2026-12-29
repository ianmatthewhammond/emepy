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

Slabs and claddings without limits continue past the solver window, so light can leave along them. Use the higher-index cladding as the background. Materials are lossless and isotropic. For curved guides see [Bends](bends.md).

## Choosing a method

| | `method="vector"` (default) | `method="fd_modes"` |
|---|---|---|
| Fields | Complete full-vector basis, open boundaries | A few finite difference modes |
| Light outside those modes | Included | Approximated |
| Accuracy | Refines itself until port powers settle within `tolerance` | Estimates the light it misses. Never reports `converged` |
| Cost | Grows quickly with the width and height of the window | Moderate on wide sections |

For the vector method, each step to a finer basis or a wider window records in `history`:

| Entry | Meaning |
|---|---|
| `change` | Largest change in any port power |
| `fringes` | How far reflections could move power, given how much the effective indices still change. Two coarse runs can agree because both miss a stop band |
| `beating` | How far power would move between ports if the indices of several guided modes changed once more. Long couplers need a fine basis to pass |
| `mismatch` | Change in junction loss expected from how far the fields reach outside the core |
| `gain` | Power created, which a lossless device cannot do |
| `radiation` | Change in bend loss that the change in effective index implies |

`uncertainty` is the largest of these in the last steps. That is evidence of convergence and not a guaranteed error bound. If it stays above `tolerance`, a warning is raised and `converged` is false. The last step repeats the solve in a wider window. If that exceeds `max_size`, the window is tested at the resolution before, and that entry has `window_test_only`.

For the fd_modes method, `uncertainty` estimates the power outside the retained modes. Nothing has been refined to confirm it, so `converged` stays false even when the estimate is small. Compare with the vector method before relying on the result.

`excitation="te0"` skips modes that the fundamental quasi-TE mode cannot couple to in a symmetric device. It is much faster, and ports are then numbered among the remaining modes.

`converged` is about powers. Phases need finer effective indices, and settle later in long devices.

Long gratings are the hardest case. Their stop band moves with the effective index, so check the spectrum as well as one wavelength. Some will not converge within the default `max_size`.

The window starts at 0.5 µm around the core and grows for weakly guiding leads. Cores with little contrast or much thinner than 0.2 µm can still fail with "Missing guided lead". Give them a larger `margin`, such as 4, and lower `densities`, such as `(1, 1.5, 2)`.

## Resolution at the walls

Fields peak at the walls of a core, and small steps scatter light through exactly that part of the field. `solve` therefore gathers its basis around all walls of the device. That is known as adaptive spatial resolution in Fourier methods. It needs no input.

The grating of the [EMEPy paper](https://doi.org/10.1364/OL.443664) shows the effect. It has 50 periods of 318 nm with widths of 0.46 and 0.54 µm. MPB gives the edges of its stop band, from which coupled mode theory predicts a peak reflection of 0.48.

| Functions | Even basis | Gathered at the walls |
|---:|---:|---:|
| 189 | 0.07 | 0.45 |
| 300 | 0.18 | 0.46 |
| 434 | 0.26 | 0.46 |
| 1173 | 0.43 | |

If the walls of the sections are spread over a wide range, as in tapers and S-bends, each section gets its own basis with walls where that section has them. Fields pass from one basis to the next at each junction without losing power.

## Using the solver directly

`emepy.Vector` gives control over the basis, window and boundary, and returns all interior waves. Its basis is even unless you pass `walls`, such as `walls=((-0.25, 0.25), (-0.11, 0.11))`. `emepy.Strip` is a faster closed-box solver for centered strips. Guided modes of a lossless guide cannot decay. A finite basis gives them a small artificial decay, which `Vector` removes by default and reports as `decay` on each solved layer.
