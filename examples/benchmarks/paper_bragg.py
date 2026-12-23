"""The Bragg grating benchmarked for the EMEPy paper, Optics Letters 47, 1383 (2022).

Prints transmission and reflection from 1.5 to 1.6 µm. Takes a few minutes.
"""

import warnings

import numpy as np

from emepy import CrossSection, Device, Si, SiO2


def grating(wavelength, periods=50, period=0.318):
    def strip(width):
        return CrossSection.strip(width, 0.22, core=float(Si(wavelength)), clad=float(SiO2(wavelength)))

    cells = [strip(0.46), strip(0.54)] * periods
    return Device([strip(0.46), *cells, strip(0.54)], [period / 2] * (2 * periods), wavelength)


if __name__ == "__main__":
    warnings.simplefilter("ignore", RuntimeWarning)  # one resolution gives no convergence estimate
    for wavelength in np.linspace(1.5, 1.6, 51):
        result = grating(wavelength).solve(excitation="te0", densities=(8,))
        print(f"{wavelength:.3f} {result.power():.4f} {result.power('left@0'):.4f}", flush=True)
