"""Independent Meep 2D TE replay of transformer blueprints, lengths in micrometers.

Requires the optional Meep Python bindings with MPB. The current geometry
contract is the centered 0.30 to 0.58 um transformer of length 0.80 um by default.
Prefer --lattice for high-transmission designs. It extracts guided powers on
the discrete field grid and supports a --reverse reciprocity test for TE0.
The default MPB readout is retained for comparison and can exhibit apparent
gain from finite-grid normalization errors. Neither path clips the result.
"""

import argparse
from contextlib import nullcontext
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
import meep as mp

V = mp.Vector3
CLAD, CORE = 1.4440224359379057, 3.47
LENGTH = 0.8


def rectangles(design, length=LENGTH):
    """Encode disjoint constant-epsilon rectangles independently of EMEPy."""
    lengths = np.asarray(design["lengths"], dtype=float)
    rows = np.asarray(design["rows"], dtype=float)
    if (
        lengths.ndim != 1
        or rows.ndim != 2
        or rows.shape[0] != len(lengths)
        or not np.all(lengths > 0)
        or not np.all(np.isfinite(rows))
        or not 0 < length <= 1.2
        or abs(lengths.sum() - length) > 1e-10
    ):
        raise ValueError("Expected finite rows and positive lengths totaling the specified region")
    cells = [(-3.0 - length / 2, 0, 3.0, 0.30, 1.0), (length / 2, 0, 3.0, 0.58, 1.0)]
    x = -length / 2
    if design["kind"] == "shape":
        if rows.shape[1] != 1 or np.any((rows <= 0) | (rows > 0.8)):
            raise ValueError("One positive full width of at most 0.8 um per row")
        for dz, (width,) in zip(lengths, rows):
            cells.append((x, 0.0, dz, width, 1.0))
            x += dz
    elif design["kind"] == "density":
        if rows.shape[1] != 8 or np.any((rows < 0) | (rows > 1)):
            raise ValueError("Expected 8 normalized density values per row")
        for dz, row in zip(lengths, rows):
            for j, rho in enumerate(row):
                if rho:
                    cells.append((x, -0.35 + 0.1 * j, dz, 0.1, rho))
            x += dz
    else:
        raise ValueError("Unknown blueprint kind")
    return cells


def lattice_pair(pair, w, res, band=1, wavelength=1.55):
    """Project native Ez planes spaced 0.1 µm onto confined scalar TE modes."""
    if (
        not isinstance(res, int)
        or res < 10
        or res % 10
        or np.shape(pair) != (2, 2 * res + 1)
        or not np.all(np.isfinite(pair))
    ):
        raise ValueError("Require two native Yee traces at an integer multiple of 10 px/um")
    if (
        not np.all(np.isfinite([w, wavelength]))
        or not 0 < w < 2
        or wavelength <= 0
        or not isinstance(band, int)
        or wavelength * res <= CORE * 2
    ):
        raise ValueError("Invalid lead, band or wavelength for this grid")
    y = np.arange(-res, res + 1) / res
    fill = np.clip((w / 2 - np.abs(y)) * res + 0.5, 0, 1)
    eps = CLAD**2 + (CORE**2 - CLAD**2) * fill
    # Courant=.5. Use the exact Yee forward difference in time.
    freq = 1 / wavelength
    dt = 0.5 / res
    omega = 2 * np.sin(np.pi * freq * dt) / dt
    off = np.diag(np.full(len(y) - 1, res**2), 1)
    vals, e = np.linalg.eigh(np.diag(omega**2 * eps - 2 * res**2) + off + off.T)
    if not 1 <= band <= len(vals) or vals[-band] < (omega * CLAD) ** 2:
        raise ValueError("unconfined lead")
    if vals[-band] >= (2 * res) ** 2:
        raise ValueError("The discrete propagating channel is unresolved")
    theta = 2 * np.arcsin(np.sqrt(vals[-band]) / (2 * res))
    # Real power crossing adjacent columns includes cos(theta/2).
    v = res * np.sin(theta) / omega
    a, b = np.array(pair) @ e[:, -band]
    p = np.exp(1j * theta * round(0.1 * res))
    if abs(p.imag) < 1.0e-3:
        raise ValueError("Two-plane readout near a phase singularity")
    f = (b - p.conjugate() * a) / (p - p.conjugate())
    return v * abs(f) ** 2, v * abs(a - f) ** 2


def _run(
    cells,
    res,
    duration,
    shift,
    wavelength,
    smooth,
    reference=None,
    band=1,
    lattice=False,
    reverse=False,
):
    f = 1 / wavelength
    size = V(0, 2)
    source = mp.EigenModeSource(
        mp.GaussianSource(f, fwidth=0.22),
        center=V(-1.8),
        size=size,
        eig_band=1,
        eig_parity=mp.ODD_Z,
        eig_match_freq=True,
        eig_resolution=2 * res,
    )
    geom = [
        mp.Block(
            center=V((-1 if reverse else 1) * (x + length / 2) + shift / res, y),
            size=V(length, width, mp.inf),
            material=mp.Medium(epsilon=CLAD**2 + rho * (CORE**2 - CLAD**2)),
        )
        for x, y, length, width, rho in cells
    ]
    sim = mp.Simulation(
        cell_size=V(5.6, 3.2),
        geometry=geom,
        resolution=res,
        default_material=mp.Medium(index=CLAD),
        eps_averaging=smooth,
        boundary_layers=[mp.PML(0.6)],
        sources=[source],
    )
    try:

        if lattice:
            probes = [
                sim.add_dft_fields([mp.Ez], [f], center=V(x), size=size, yee_grid=True)
                for x in (-1.2, -1.1, 1.2, 1.3)
            ]
            sim.run(until_after_sources=duration)
            fields = [sim.get_dft_array(m, mp.Ez, 0) for m in probes]
            pin, r = lattice_pair(fields[:2], 0.58 if reverse else 0.30, res, 1, wavelength)
            t, back = lattice_pair(fields[2:], 0.30 if reverse else 0.58, res, band, wavelength)
            if not pin > 0:
                raise ArithmeticError("Missing incident power on the native grid")
            return dict(T=t / pin, R=r / pin, back=back / pin, input_power=pin)

        def monitor(x):
            return sim.add_mode_monitor([f], mp.ModeRegion(center=V(x), size=size), yee_grid=True)

        left, right = monitor(-1.2), monitor(1.2)
        if reference is not None:
            reflected = monitor(-1.2)
            sim.load_minus_flux_data(reflected, reference)
        sim.run(until_after_sources=duration)

        def project(port, index=1):
            alpha = sim.get_eigenmode_coefficients(
                port, [index], eig_parity=mp.ODD_Z, eig_resolution=2 * res
            ).alpha[0, 0]
            return np.abs(alpha) ** 2

        pin, raw = project(left)
        pout, back = project(right, band)
        if reference is None:
            return sim.get_flux_data(left), dict(
                straight_T=pout / pin, straight_R=raw / pin, incident=pin
            )
        residual, correction = project(reflected)
        return dict(
            T_device_norm=pout / pin,
            R_raw=raw / pin,
            back_right=back / pin,
            input_residual=residual / pin,
            input_power=pin,
            output_power=pout,
            reflected_power=correction,
        )
    finally:
        sim.reset_meep()


@lru_cache(maxsize=8)
def _straight(*settings):
    return _run([(-3.4, 0, 6.8, 0.30, 1.0)], *settings)


def replay(
    design,
    res,
    *,
    duration=45.0,
    shift=0.0,
    wavelength=1.55,
    smooth=True,
    band=1,
    length=LENGTH,
    lattice=False,
    reverse=False
):
    """Normalize using a straight lead or two distinct in-device Ez planes."""
    if (
        not isinstance(res, int)
        or res < 10
        or not np.all(np.isfinite([shift, duration, wavelength]))
        or abs(shift) > 1
        or wavelength <= 0
        or duration <= 0
    ):
        raise ValueError("Invalid resolution, shift in cells, duration or wavelength")
    start = time.monotonic()
    if not isinstance(band, int) or band not in (1, 2):
        raise ValueError("Use band 1 (fundamental) or 2 (odd)")
    cells = rectangles(design, length)
    settings = (res, duration, shift, wavelength, smooth)
    if reverse:
        if not lattice or band != 1:
            raise ValueError("Reverse is supported only for fundamental lattice readout")
    if lattice:
        if res % 10 or not smooth or wavelength * res <= CORE * 2:
            raise ValueError(
                "Lattice readout requires smooth leads, resolved wavelengths and multiples of 10 px/um"
            )
        results = _run(cells, *settings, band=band, lattice=True, reverse=reverse)
        return dict(
            design=design,
            res=res,
            band=band,
            length=length,
            duration=duration,
            shift=shift,
            wavelength=wavelength,
            smooth=smooth,
            meep=mp.__version__,
            lattice=True,
            reverse=reverse,
            **results,
            seconds=time.monotonic() - start
        )
    reference, control = _straight(*settings)
    dev = _run(cells, *settings, reference=reference, band=band)
    return dict(
        design=design,
        res=res,
        band=band,
        length=length,
        duration=duration,
        shift=shift,
        wavelength=wavelength,
        smooth=smooth,
        meep=mp.__version__,
        **control,
        **dev,
        T=dev["output_power"] / control["incident"],
        R=dev["reflected_power"] / control["incident"],
        seconds=time.monotonic() - start
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("designs", nargs="+", type=Path)
    parser.add_argument("--res", nargs="+", type=int, default=[40, 80, 120])
    parser.add_argument("--band", type=int, choices=[1, 2], default=1, help="output MPB band")
    parser.add_argument("--length", type=float, default=LENGTH, help="expected total length in um")
    parser.add_argument("--duration", type=float, default=45.0)
    parser.add_argument("--shift", type=float, default=0.0, help="longitudinal shift in grid cells")
    parser.add_argument("--wavelength", type=float, default=1.55)
    parser.add_argument("--staircase", action="store_true", help="disable subpixel averaging")
    parser.add_argument("--output", type=Path, help="write clean JSON lines to a fresh file")
    parser.add_argument(
        "--lattice", action="store_true", help="use two native Yee Ez traces per lead"
    )
    parser.add_argument(
        "--reverse",
        action="store_true",
        help="reverse the geometry for a lattice reciprocity check",
    )
    args = parser.parse_args()
    mp.verbosity(0)
    with args.output.open("x") if args.output else nullcontext() as out:
        for res in args.res:
            for path in args.designs:
                row = replay(
                    json.loads(path.read_text()),
                    res,
                    duration=args.duration,
                    shift=args.shift,
                    wavelength=args.wavelength,
                    smooth=not args.staircase,
                    band=args.band,
                    length=args.length,
                    lattice=args.lattice,
                    reverse=args.reverse,
                )
                line = json.dumps(row, allow_nan=False)
                print(line, flush=True)
                if out:
                    print(line, file=out, flush=True)


if __name__ == "__main__":
    main()
