"""Two-pass field reconstruction with transparent, additive modal sources."""
import numpy as np

from emepy.network import solve, through


def coefficients(values, size):
    values = np.asarray([] if values is None else values, dtype=complex)
    if values.ndim != 1 or len(values) > size or not np.isfinite(values).all():
        raise ValueError(f"Expected at most {size} finite incident modal amplitudes")
    return np.pad(values, (0, size-len(values)))


def _segments(eme, sources):
    """Yield (S, left count, source, segment) in physical order.

    At a join a forward source belongs to the downstream medium. A backward
    source belongs to the upstream medium. Cuts evaluate the right-hand limit.
    """
    sections = eme.activated_layers[0]
    total = eme._get_total_length()*eme.num_periods
    cuts = np.cumsum([0.] + [l.length for l in sections]*eme.num_periods)
    cuts[-1] = total
    by_section = {}
    for source in sources:
        z = source.z
        if z is None or not 0 <= z <= total:
            raise ValueError("Sources must be within the device")
        i = np.searchsorted(cuts, z)
        for j in (i-1, i):
            if 0 <= j < len(cuts) and np.isclose(z, cuts[j], atol=1e-12, rtol=1e-13):
                z = cuts[j]
                break
        index = np.searchsorted(cuts, z, side="right" if source.k else "left")-1
        if not 0 <= index < len(cuts)-1:
            raise ValueError("Endpoint sources must point into the device")
        by_section.setdefault(index, {}).setdefault(z, []).append(source)
    for i, (start, end) in enumerate(zip(cuts, cuts[1:])):
        j = i % len(sections)
        layer = sections[j]
        n = layer.num_modes
        if i:
            join = eme.parts[2*j-1] if j else eme.return_join
            yield join.s_params[0], join.left_ports, 0., None
        points = by_section.get(i, {})
        for z in sorted(set(points) | {end}):
            if z > start or start == end:
                yield layer.propagation(z-start), n, 0., (start, z, layer)
            if z in points:
                offset = np.zeros(2*n, complex)
                for source in points[z]:
                    offset[n:2*n] += coefficients(source.mode_coeffs, n) if source.k else 0
                    offset[:n] += coefficients(source.mode_coeffs, n) if not source.k else 0
                yield through(n), n, offset, None
            start = z


def amplitudes(eme, sources, left, right):
    """Store the affine reflection of each suffix, then sweep forward once."""
    blocks = list(_segments(eme, sources))
    reflection = np.zeros((len(right),len(right)), complex)
    incident = right
    transfers = []
    for s, n, offset, segment in reversed(blocks):
        k = len(s)-n
        up, down = (0, 0) if np.isscalar(offset) else (offset[:n], offset[n:])
        # Forward amplitude leaving this block as a function of that entering.
        t = solve(np.eye(k)-s[n:,n:]@reflection,
                  np.column_stack((s[n:,:n], s[n:,n:]@incident + down)))
        transfers.append((t, reflection, incident, segment))
        reflection, incident = (
            s[:n,:n] + s[:n,n:] @ reflection @ t[:,:n],
            s[:n,n:] @ (reflection @ t[:,n] + incident) + up,
        )
    segments = []
    for transfer, reflection, incident, segment in reversed(transfers):
        outgoing = transfer[:,:-1] @ left + transfer[:,-1]
        if segment is not None:
            segments.append((*segment, left, reflection @ outgoing + incident))
        left = outgoing
    return segments


def _slice(monitor):
    if monitor.axes in ("xy", "xyz"):
        return np.s_[:, :]
    grid = monitor.grid_y if monitor.axes == "xz" else monitor.grid_x
    point = len(grid)//2 if monitor.location is None else np.argmin(abs(grid-monitor.location))
    return np.s_[:, point] if monitor.axes == "xz" else np.s_[point, :]


def fill(monitor, segments):
    """Evaluate each selected cut in its local basis. Backward Ez,Hx,Hy change sign."""
    ends = [s[1] for s in segments]
    ids = np.searchsorted(ends, monitor.grid_z+1e-13, side="right").clip(max=len(segments)-1)
    index = _slice(monitor)
    for j in np.unique(ids):
        start,end,layer,fwd,back = segments[j]
        points = np.flatnonzero(ids == j)
        z = monitor.grid_z[points]
        if not np.array_equal(layer.modes[0].x, monitor.grid_x) or not np.array_equal(layer.modes[0].y, monitor.grid_y):
            raise ValueError("Monitor grid changed. Recreate monitors on the solved grid")
        f = fwd[:,None] * np.exp(1j*layer.beta[:,None]*(z-start))
        b = back[:,None] * np.exp(1j*layer.beta[:,None]*(end-z))
        for i, component in enumerate(monitor.components):
            if component == "n":
                values = layer.modes[0].n[index][...,None]
            else:
                amplitudes = f-b if component in ("Hx","Hy","Ez") else f+b
                basis = np.stack([getattr(mode,component)[index] for mode in layer.modes],axis=-1)
                values = basis @ amplitudes
            if monitor.axes == "xy":
                monitor.field[i] = values[...,0]
            else:
                monitor.field[i][...,points] = values
