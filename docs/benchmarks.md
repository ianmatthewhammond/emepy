# Benchmarks

Silicon guides 220 nm thick in silica at 1.55 µm with vertical walls, unless noted.

## Bragg grating of the EMEPy paper

This is the grating benchmarked for [the EMEPy paper](https://doi.org/10.1364/OL.443664): 50 periods of 318 nm with widths of 0.46 and 0.54 µm. The three 2022 curves are read from the figure in the history of this repository.

![Transmission of the grating](images/paper_bragg.png)

| | Lowest transmission | Wavelength |
|---|---:|---:|
| EMEPy, 189 functions | 0.55 | 1.547 µm |
| EMEPy, 434 functions, near the minimum | 0.53 | 1.547 µm |
| MPB band edges with coupled mode theory | 0.52 | 1.547 µm |
| EMEPy with neural networks, 2022 | 0.62 | 1.550 µm |
| Lumerical EME, 2022 | 0.68 | 1.550 µm |
| Lumerical FDTD, 2022 | 0.24 | 1.550 µm |

MPB gives band edges at 1.5419 and 1.5520 µm, at 40 pixels per period. The much deeper FDTD curve has not been explained. `examples/benchmarks/paper_bragg.py` computes the EMEPy curve.

## Taper of the EMEPy paper

A guide narrows from 0.8 by 0.3 µm to 0.25 by 0.15 µm over 2 µm, in 19 steps as in 2022.

| | Transmission |
|---|---:|
| EMEPy, uncertainty 0.003 | 0.640 |
| Meep at 20, 30 and 40 pixels per µm | 0.48, 0.59, 0.60 |
| Meep at 30, relative to a straight tip | 0.63 |
| EMEPy with neural networks, 2022 | 0.93 |
| EMEPy with Lumerical's modes, 2022 | 0.89 |

The 2022 runs kept one mode per section, which cannot show the light that the tip radiates. The mode of the tip reaches far into the oxide, so Meep needs fine pixels and still rises with them.

## Directional couplers

The difference between the effective indices of the two supermodes sets how fast light crosses between guides 0.5 µm wide.

| Gap | EMEPy | MPB | Lumerical FDTD |
|---:|---:|---:|---:|
| 236 nm | 0.0149 | 0.0149 | 0.0149 |
| 270 nm | 0.0111 | 0.0113 | |

The FDTD value is the slope over four lengths in [gdsfactory's stored simulations](https://github.com/gdsfactory/gdsfactory-test-data).

Power that crosses in whole couplers, `coupler(gap=0.236, dy=5, dx=10)` with its S-bends:

| Length | EMEPy, 462 functions | EMEPy, 792 functions | Lumerical FDTD |
|---:|---:|---:|---:|
| 0 | 0.010 | 0.005 | 0.007 |
| 5 µm | 0.064 | 0.048 | 0.054 |
| 10 µm | 0.158 | 0.133 | 0.141 |
| 20 µm | 0.431 | 0.393 | 0.401 |

These use slices of 0.25 µm. Slices of 0.5 µm scatter most of the light in the S-bends, which `solve` notices. Left to refine itself with `tolerance=0.03`, the 10 µm coupler converges to 0.152 with an uncertainty of 0.025. That took 18 minutes and 2 GB on a busy 2009 Mac Pro.

## Bends

Transmission of the fundamental mode of a guide 0.5 µm wide through 90 degrees:

| Bend | EMEPy | Meep, run for this comparison | Stored in gdsfactory's data |
|---|---:|---:|---:|
| Circular, 2 µm | 0.983 | 0.984 | 0.986 |
| Euler, 3 µm, `p=0.5` | 0.9998 | 0.9993 | 0.990 |

The circular Meep run used an index of 3.48 instead of 3.476. The stored Euler result is from Meep at 30 pixels per µm.

## Components from gdsfactory

These are defaults, with walls tilted by 10 degrees, solved with `tolerance=0.02`. The tapers are those of the EME notebook and tests in gplugins.

| Component | Power from `o1` | Uncertainty |
|---|---|---:|
| `taper`, 0.5 to 2 µm, 10 µm long | 0.993 | 0.015 |
| `taper`, 0.5 to 2 µm, 1 µm long | 0.70 | 0.017 |
| `taper_cross_section_linear` | 0.999 | 0.005 |
| `taper_cross_section_sine` | 0.999 | 0.002 |
| `bend_euler` | 0.9999 | 0.0001 |
| `bend_s` | 0.9998 | 0.0001 |
| `mmi1x2` | 0.481 and 0.481 | 0.012 |
| `mmi2x2` | 0.203 and 0.336 | 0.011 |

With vertical walls `mmi2x2` gives 0.203 and 0.335, with an uncertainty of 0.009. A stored Lumerical FDTD run on a coarse mesh gives 0.15 and 0.24, with the same ratio and more loss. With 3 µm tapers EMEPy gives 0.20 and 0.33, and Meep gives 0.23 and 0.31 at 20 pixels per µm and 0.21 and 0.32 at 30.

`crossing` and ring couplers are rejected, because EME needs one propagation axis.
