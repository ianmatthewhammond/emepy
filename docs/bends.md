# Bends

```python
from emepy import CrossSection, arc, euler

guide = CrossSection.strip(0.5, core=3.48, clad=1.44)
bend = arc(guide, radius=5.0, angle=90)
result = bend.solve(excitation="te0", port_modes=1)

print(result.power())  # 0.997, or 0.014 dB lost
```

`euler(guide, radius, angle, p=1.0, slices=20)` has a curvature that rises and falls evenly, so it joins straight guides without a jump. `radius` is its smallest one. Raise `slices` until powers settle, because `solve` does not refine them.

For any other curve, give the sections of a device a curvature:

```python
from emepy import Device

s_bend = Device([guide, guide.bent(1 / 5), guide.bent(-1 / 5), guide], [3.0, 3.0])
```

`curvature` is one over the radius, and positive toward +x. The radius and the length are those of the path through the middle of the core, or of the line `x = axis` if you set `axis`. Leads and ports are straight.

For a bend drawn in gdsfactory see [Layouts](layout.md).

## How it works

In coordinates that follow the curve, Maxwell's equations are those of a straight guide with changed materials. Transverse constants are multiplied by h and longitudinal ones divided by it, where h is the length along the curve relative to its axis. This is exact. Transverse fields keep their meaning, so straight and bent sections join like any others. Loss comes from light that reaches the absorber, and from the mismatch where the curvature jumps.

| Check | Result |
|---|---|
| Slab bends against Bessel functions, radius 2 and 3 µm | Index within 0.004, loss rate within 12% |
| 0.6 by 0.3 µm guide of index 2.4, 90° at 4 µm | 0.782. Meep gives 0.787 at 20 pixels per µm |
| Silicon strip of 0.5 by 0.22 µm, 90° at 2 µm | 0.982. Meep gives 0.984 at 25 and 35 pixels per µm |
| The 0.6 by 0.3 µm guide at 2.5 µm | 0.561. Meep gives 0.585 and 0.573 at 16 and 24 pixels per µm, still falling |

## Limits

- The radius must exceed half the solver window, about 1.5 µm for a silicon strip. Tighter bends raise an error.
- Only the vector method solves bends.
- A higher mode close to cutoff loses much more light than the fundamental one, and can hold up convergence. `port_modes=1` leaves it out of the result. Light that couples into it still counts as lost.
- `uncertainty` includes how much the loss would change with the remaining change of the effective index, because the loss depends on it exponentially. `history` lists it as `radiation`.
- A finite basis gives guided modes a small false decay. It is measured on the same guide without the bend and taken off.
