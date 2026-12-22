"""S-only parameter sweeps. Rebuild dispersive layers explicitly at each wavelength."""
from dataclasses import replace

import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import linear_sum_assignment
from emepy.eme import EME
from emepy.scattering import traces


def sweep(eme, *, lengths=None, periods=None, mode_counts=None):
    """Vary one parameter, preserving the caller's monitors, layers and state.

    lengths and mode_counts supply one row per point, one entry per layer.
    Returns a list because the number of external ports may change.
    """
    if sum(v is not None for v in (lengths, periods, mode_counts)) != 1:
        raise ValueError("Choose one of lengths, periods, mode_counts")
    results = []
    solver = EME(method=eme.method, num_periods=eme.num_periods, mode_buffer=eme.mode_buffer,
                 require_partner=eme.require_partner, tolerance=eme.tolerance)
    solver.cache = eme.cache
    values = next(v for v in (lengths, periods, mode_counts) if v is not None)
    for value in values:
        if periods is not None:
            solver.num_periods = value
            solver.layers = [replace(l) for l in eme.layers]
        else:
            name = "length" if lengths is not None else "num_modes"
            solver.layers = [replace(l, **{name:v}) for l,v in zip(eme.layers,value,strict=True)]
        results.append(solver.propagate().s_parameters().copy())
    return results


def _match(previous, current):
    n = len(previous)
    if len(current) != n:
        raise ValueError("Keep a constant number of modes when tracking")
    e,h = traces(previous+current)
    overlap = (e[:,:n].conj().T@h[:,n:] + h[:,:n].conj().T@e[:,n:])/2
    rows,cols = linear_sum_assignment(-abs(overlap)**2)
    weights = overlap[rows,cols]
    if np.any(abs(weights) < .5):
        raise ValueError("Ambiguous mode tracking. Reduce wavelength step or enlarge the basis")
    transform = np.eye(n)[:,cols]*np.exp(-1j*np.angle(weights))
    return transform, [current[j]*phase for j,phase in zip(cols,transform[cols,rows])]


def wavelength_sweep(factory, wavelengths):
    """factory(wavelength_um) returns a fresh EME with dispersive layers.

    Align external nondegenerate mode order and phase on a fixed mesh. A
    general degenerate subspace requires tracking a whole basis separately.
    """
    result, previous = [], None
    for wl in wavelengths:
        eme = factory(wl)
        s = eme.propagate().s_parameters()[0]
        if eme.wavelength != wl:
            raise ValueError("Factory returned the wrong wavelength")
        ports = [eme.parts[0].modes[:eme.network.left_ports], eme.parts[-1].modes[:eme.network.right_ports]]
        for modes in ports:
            idx = np.array([m.neff for m in modes])
            if np.any(np.abs(idx[:,None]-idx[None,:])[np.triu_indices(len(idx),1)] < 1e-6):
                raise ValueError("Track the degenerate port subspace separately")
        if previous is not None:
            aligned = [_match(a,b) for a,b in zip(previous, ports)]
            t = block_diag(*(entry[0] for entry in aligned))
            s = t.conj().T@s@t
            ports = [entry[1] for entry in aligned]
        previous = ports
        result.append(s)
    return np.stack(result)
