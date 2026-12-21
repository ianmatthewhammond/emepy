"""Components for Simphony 0.7 and SAX from solved scattering matrices."""

import numpy as np


def sampled_model(wavelengths, scattering, ports):
    """Freeze aligned complex S[wl, out, in] as a Simphony component.

    Wavelengths are in µm. Multiple samples use linear complex interpolation.
    A single sample is valid only at the solved wavelength. Out-of-band
    NumPy requests raise. JAX arrays and tracers return NaN outside the band.
    """
    if np.iscomplexobj(wavelengths):
        raise ValueError("Wavelengths must be real")
    grid = np.atleast_1d(np.array(wavelengths, dtype=float, copy=True))
    if (
        grid.ndim != 1
        or not grid.size
        or not np.isfinite(grid).all()
        or grid[0] <= 0
        or np.any(np.diff(grid) <= 0)
    ):
        raise ValueError("Expected finite, positive, increasing wavelengths in µm")
    names = tuple(ports)
    if (
        not names
        or len(set(names)) != len(names)
        or any(not isinstance(p, str) or not p or "," in p for p in names)
    ):
        raise ValueError("Use distinct nonempty port names without commas")
    data = np.array(scattering, dtype=complex, copy=True)
    if data.shape != (len(grid), len(names), len(names)) or not np.isfinite(data).all():
        raise ValueError("Expected finite S[wavelength, output, input] matching ports")
    data.flags.writeable = False
    # ClassicalSim.run indexes the dictionary as (detector, laser).
    values = {(out, inp): data[:, i, j] for i, out in enumerate(names) for j, inp in enumerate(names)}

    def component(wl=float(grid[0])):
        xp = np
        if hasattr(wl, "aval"):
            import jax.numpy as jnp

            xp = jnp
        w = xp.asarray(wl)
        if w.ndim > 1 or w.size == 0 or xp.iscomplexobj(w):
            raise ValueError("wl must be a real scalar or nonempty vector in µm")
        if xp is np:
            if not np.all((w >= grid[0]) & (w <= grid[-1])):
                raise ValueError(f"Recompute EME outside [{grid[0]}, {grid[-1]}] µm")
            if w.ndim == 0 and len(grid) == 1:
                return {k: v[0] for k, v in values.items()}
            if np.array_equal(w, grid):
                return values.copy()
            if len(grid) == 1:
                return {k: np.broadcast_to(v, w.shape) for k, v in values.items()}
        if len(grid) == 1:
            return {k: xp.where(w == grid[0], v[0], np.nan) for k, v in values.items()}
        return {k: xp.interp(w, grid, v, left=np.nan, right=np.nan) for k, v in values.items()}

    return component
