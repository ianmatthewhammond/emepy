"""Mode reuse keyed on the actual sampled operator and material grid."""
from collections import OrderedDict
from copy import deepcopy, copy
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from functools import lru_cache

import numpy as np

from emepy.fd import MSEMpy
from emepy.models import ActivatedLayer


@lru_cache(maxsize=1)
def _version():
    try:
        return version("ElectroMagneticPython")
    except PackageNotFoundError:
        return None


def key(solver, count):
    """Unknown backends must opt in via a future adapter. Never hash object repr."""
    if type(solver) is not MSEMpy or _version() is None:
        return None
    x, y = solver.x, solver.y
    xc, yc = (x[1:]+x[:-1])/2, (y[1:]+y[:-1])/2
    digest = sha256()
    for field in (x, y, solver.epsfunc(xc, yc), solver.epsfunc(x, y)):
        a = np.ascontiguousarray(field)
        if a.dtype.hasobject or not np.isfinite(a).all():
            return None
        digest.update(str((a.shape, a.dtype.str)).encode())
        digest.update(a.tobytes())
    return (_version(), solver.wl, solver.accuracy, solver.boundary, solver.PML, count, digest.digest())


class ModeCache:
    """Per-EME LRU. Each caller receives independent writable field arrays."""
    def __init__(self, capacity=8):
        self.entries = OrderedDict()
        self.capacity = capacity
        self.solves = 0

    def activate(self, layer, buffer):
        solver = layer.mode_solver
        if layer.length < 0 or not np.isfinite(layer.length) or layer.num_modes < 1:
            raise ValueError("Layer needs finite nonnegative length and at least one mode")
        if getattr(solver, "wl", layer.wavelength) != layer.wavelength:
            raise ValueError("Rebuild the mode solver and materials at the requested wavelength")
        count = layer.num_modes + buffer
        tag = key(solver, count)
        if tag is not None and tag in self.entries:
            self.entries.move_to_end(tag)
            modes = self.entries[tag]
        else:
            if type(solver) is MSEMpy:
                # Do not retain a second copy of the raw FD solver in each layer.
                solver = copy(solver)
                solver.num_modes = count
            elif getattr(solver, "num_modes", count) < count:
                raise ValueError("Provider has too few modes for the requested buffer")
            solver.solve()
            self.solves += 1
            modes = [solver.get_mode(i) for i in range(count)]
            if isinstance(solver, MSEMpy):
                for mode in modes:
                    mode.zero_phase()
            if tag is not None and self.capacity:
                self.entries[tag] = deepcopy(modes)
                if len(self.entries) > self.capacity:
                    self.entries.popitem(last=False)
        for index, m in enumerate(modes):
            if not np.isfinite(m.neff) or abs(np.imag(m.neff)) > 1e-8 or np.real(m.neff) <= 0:
                raise ValueError(f"Mode {index} is not lossless and propagating. Reduce num_modes or mode_buffer")
        try:
            active = ActivatedLayer(modes, layer.wavelength, layer.length)
        except ValueError as exc:
            if buffer:
                raise ValueError("All modes including mode_buffer require positive forward flux") from exc
            raise
        layer.activated_layers = {0: [active]}
        return active
