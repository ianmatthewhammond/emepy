"""Independent broadband Meep TE0 to TE1 validation of 0.60 µm devices.

The JSON design contains lengths in µm and one flattened list of disjoint
transverse (lower, upper) edges per row. A signed full-width bias changes
every interval and both leads, keeping centers and lengths fixed.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import meep as mp

if __package__:
    from .autodesign_meep import CLAD, CORE, V, lattice_pair
else:
    from autodesign_meep import CLAD, CORE, V, lattice_pair

WAVELENGTHS = (1.5, 1.525, 1.55, 1.575, 1.6)
BIASES = (-0.02, -0.01, 0.0, 0.01, 0.02)


def rectangles(design, bias):
    """Return center x, center y, length, width for every rectangle in µm."""
    lengths = np.asarray(design["lengths"])
    rows = design["rows"]
    if (
        lengths.dtype.kind not in "iuf"
        or lengths.ndim != 1
        or len(lengths) != len(rows)
        or not np.all(np.isfinite(lengths) & (lengths > 0))
        or abs(lengths.sum() - 0.6) > 1e-10
    ):
        raise ValueError("Need one positive length per section totaling 0.6 µm")
    if not np.isfinite(bias) or abs(bias) > 0.02:
        raise ValueError("Full-width bias must be within ±0.02 µm")
    rects = [(-1.8, 0, 3, 0.30 + bias), (1.8, 0, 3, 0.58 + bias)]
    x = -0.3
    for row, dz in zip(rows, lengths):
        edges = np.asarray(row)
        if (
            edges.ndim != 1
            or edges.dtype.kind not in "iuf"
            or not edges.size
            or edges.size % 2
            or not np.isfinite(edges).all()
            or not np.all(np.diff(edges) > 0)
        ):
            raise ValueError("Need sorted disjoint nonempty transverse intervals")
        lo = edges[::2] - bias / 2
        hi = edges[1::2] + bias / 2
        if np.any(lo >= hi) or np.any(lo[1:] <= hi[:-1]) or np.any(lo < -0.9) or np.any(hi > 0.9):
            raise ValueError("Biased intervals overlap, collapse or leave the aperture")
        for a, b in zip(lo, hi):
            rects.append((x + dz / 2, (a + b) / 2, dz, b - a))
        x += dz
    return rects


def replay(design, res, bias, *, duration=45.0, source=1.55, shift=0.0):
    """Read two input and three output bands from native Yee Ez traces."""
    start = time.monotonic()
    if (
        not isinstance(res, int)
        or res < 20
        or res % 10
        or not 1.5 <= source <= 1.6
        or not np.isfinite(duration)
        or duration <= 0
        or not abs(shift) <= 1
    ):
        raise ValueError("Invalid resolution, duration, source wavelength or grid shift")
    rects = rectangles(design, bias)
    core = mp.Medium(index=CORE)
    geometry = [
        mp.Block(size=V(dx, dy, mp.inf), center=V(x + shift / res, y), material=core)
        for x, y, dx, dy in rects
    ]
    size = V(0, 2)
    pulse = mp.EigenModeSource(
        mp.GaussianSource(1 / source, fwidth=0.22),
        center=V(-1.8),
        size=size,
        eig_band=1,
        eig_parity=mp.ODD_Z,
        eig_match_freq=True,
        eig_resolution=2 * res,
    )
    sim = mp.Simulation(
        cell_size=V(5.6, 3.2),
        geometry=geometry,
        resolution=res,
        default_material=mp.Medium(index=CLAD),
        eps_averaging=True,
        boundary_layers=[mp.PML(0.6)],
        sources=[pulse],
    )
    try:
        freq = [1 / w for w in WAVELENGTHS]
        probes = [
            sim.add_dft_fields([mp.Ez], freq, center=V(x), size=size, yee_grid=True)
            for x in (-1.2, -1.1, 1.2, 1.3)
        ]
        sim.run(until_after_sources=duration)
        results = []
        for j, w in enumerate(WAVELENGTHS):
            ez = [sim.get_dft_array(mon, mp.Ez, j) for mon in probes]
            pin, r0 = lattice_pair(ez[:2], 0.30 + bias, res, 1, w)
            if not pin > 0:
                raise ArithmeticError("No measurable input")
            unwanted, r1 = lattice_pair(ez[:2], 0.30 + bias, res, 2, w)
            t, b = (
                np.asarray(
                    [lattice_pair(ez[2:], 0.58 + bias, res, band, w) for band in (1, 2, 3)]
                ).T
                / pin
            )
            results.append(
                dict(
                    wavelength=w,
                    bias=bias,
                    T=t[1],
                    T0=t[0],
                    T2=t[2],
                    R0=r0 / pin,
                    R1=r1 / pin,
                    pin=pin,
                    unwanted=unwanted / pin,
                    back=sum(b),
                    guided=sum(t) + (r0 + r1) / pin,
                )
            )
        return dict(
            design=design,
            res=res,
            bias=bias,
            source=source,
            shift=shift,
            duration=duration,
            meep=mp.__version__,
            samples=results,
            seconds=time.monotonic() - start,
        )
    finally:
        sim.reset_meep()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("design", type=Path)
    p.add_argument("--output", type=Path, required=True, help="fresh results JSONL")
    p.add_argument("--res", nargs="+", type=int, default=[40, 80])
    p.add_argument("--bias", nargs="+", type=float, default=BIASES)
    p.add_argument("--duration", type=float, default=45.0)
    p.add_argument("--source", type=float, default=1.55)
    p.add_argument("--shift", type=float, default=0.0, help="longitudinal shift in cells")
    args = p.parse_args()
    mp.verbosity(0)
    raw = args.design.read_bytes()
    design = json.loads(raw)
    with args.output.open("x") as f:
        for bias in args.bias:
            for res in args.res:
                result = replay(
                    design, res, bias, duration=args.duration, source=args.source, shift=args.shift
                )
                result["input_sha256"] = hashlib.sha256(raw).hexdigest()
                print(json.dumps(result, allow_nan=False), file=f, flush=True)
                print(
                    f'Completed {res} px/µm at {bias:+.3f} µm in {result["seconds"]:.1f} s',
                    flush=True,
                )


if __name__ == "__main__":
    main()
