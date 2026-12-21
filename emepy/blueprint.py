"""Serializable, immutable design coordinates for a longitudinal device."""

from dataclasses import asdict, dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Blueprint:
    """Lengths and full widths in µm. Density rows run from negative to positive x."""

    kind: str
    rows: tuple
    lengths: tuple

    def __post_init__(self):
        x, lengths = np.asarray(self.rows), np.asarray(self.lengths)
        if (
            x.ndim != 2
            or not x.size
            or lengths.shape != (len(x),)
            or any(v.dtype.kind not in "iuf" or not np.isfinite(v).all() for v in (x, lengths))
            or np.any(lengths <= 0)
        ):
            raise ValueError("Need a rectangular design and one positive length per row")
        if self.kind == "shape":
            if x.shape[1] != 1 or np.any(x <= 0):
                raise ValueError("Expected one positive full width per row")
        elif self.kind == "density":
            if np.any((x < 0) | (x > 1)):
                raise ValueError("Densities must lie in [0,1]")
        else:
            raise ValueError("Unknown representation")
        object.__setattr__(self, "rows", tuple(tuple(map(float, row)) for row in x))
        object.__setattr__(self, "lengths", tuple(map(float, lengths)))

    @property
    def x(self):
        return np.asarray(self.rows).ravel()

    def with_x(self, x):
        x = np.asarray(x)
        if x.shape != self.x.shape:
            raise ValueError("Expected flat parameters for this design")
        return self.replace(rows=x.reshape(np.shape(self.rows)))

    def replace(self, **changes):
        return replace(self, **changes)

    def data(self):
        return asdict(self)
