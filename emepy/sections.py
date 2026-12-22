"""Cross-sections shared by every solver. All dimensions are in micrometers.

x is transverse in the plane of the chip, y is vertical and z is the
propagation direction.
"""

from dataclasses import dataclass, replace

import numpy as np


def _span(values, name):
    lo, hi = (None if v is None else float(v) for v in values)
    if any(v is not None and not np.isfinite(v) for v in (lo, hi)):
        raise ValueError(f"{name} limits must be finite, or None for no limit")
    if lo is not None and hi is not None and lo >= hi:
        raise ValueError(f"{name} limits must increase")
    return lo, hi


@dataclass(frozen=True)
class Block:
    """An axis-aligned block of one material. None leaves a side unlimited."""

    x: tuple
    y: tuple
    index: float

    def __post_init__(self):
        object.__setattr__(self, "x", _span(self.x, "x"))
        object.__setattr__(self, "y", _span(self.y, "y"))
        if not np.isrealobj(self.index) or not 0 < self.index < np.inf:
            raise ValueError("Index must be positive and real")
        object.__setattr__(self, "index", float(self.index))


@dataclass(frozen=True)
class CrossSection:
    """Blocks over a uniform background. Later blocks cover earlier ones.

    curvature is one over the bend radius, positive when the guide turns toward
    +x and zero when it is straight. The radius and the length of a bent section
    are those of the line x = axis, usually the middle of the core.
    """

    blocks: tuple
    background: float
    curvature: float = 0.0
    axis: float = 0.0

    def __post_init__(self):
        blocks = tuple(b if isinstance(b, Block) else Block(**b) for b in self.blocks)
        object.__setattr__(self, "blocks", blocks)
        if not np.isrealobj(self.background) or not 0 < self.background < np.inf:
            raise ValueError("Background index must be positive and real")
        object.__setattr__(self, "background", float(self.background))
        if not all(np.isrealobj(v) and np.isfinite(v) for v in (self.curvature, self.axis)):
            raise ValueError("Curvature and axis must be finite and real")
        object.__setattr__(self, "curvature", float(self.curvature) + 0.0)
        # The axis has no meaning for a straight section.
        object.__setattr__(self, "axis", float(self.axis) + 0.0 if self.curvature else 0.0)

    @classmethod
    def strip(cls, width, height=0.22, *, core, clad, x=0.0, y=0.0):
        """One rectangular core centered on (x, y)."""
        block = Block((x - width / 2, x + width / 2), (y - height / 2, y + height / 2), core)
        return cls((block,), clad)

    def data(self):
        """Plain values for JSON. ``CrossSection(**data)`` restores the section."""
        blocks = [dict(x=list(b.x), y=list(b.y), index=b.index) for b in self.blocks]
        bend = dict(curvature=self.curvature, axis=self.axis) if self.curvature else {}
        return dict(blocks=blocks, background=self.background, **bend)

    def bent(self, curvature, axis=None):
        """The same section on a curve. The axis is the middle of the core unless given."""
        if axis is None:
            spans = [v for b in self.blocks if b.index > self.background for v in b.x if v is not None]
            axis = (min(spans) + max(spans)) / 2 if spans else 0.0
        return replace(self, curvature=curvature, axis=axis)

    def shifted(self, dx=0.0, dy=0.0):
        def move(span, d):
            return tuple(None if v is None else v + d for v in span)

        blocks = tuple(Block(move(b.x, dx), move(b.y, dy), b.index) for b in self.blocks)
        return replace(self, blocks=blocks, axis=self.axis + dx)

    def centered(self):
        """The same section with the middle of its core at the origin."""
        spans = [[v for b in self.blocks if b.index > self.background for v in getattr(b, k) if v is not None]
                 for k in "xy"]
        if not all(spans):
            raise ValueError("The section has no core above the background index")
        moved = self.shifted(*(-(min(v) + max(v)) / 2 for v in spans))
        # Shifting rounds. Leave no trace of where the section was drawn.
        blocks = (Block(*(tuple(None if v is None else round(v, 9) + 0.0 for v in span) for span in (b.x, b.y)),
                        b.index) for b in moved.blocks)
        return replace(moved, blocks=tuple(blocks), axis=round(moved.axis, 9))

    def pixels(self, box, background=None):
        """Exact map of this section inside a centered window (width, height)."""
        if background is not None and not np.isclose(background, self.background, rtol=1e-12):
            raise ValueError("The solver cladding must match the section background")
        edges = []
        for size, name in zip(box, "xy"):
            half = size / 2
            cuts = [v for b in self.blocks for v in getattr(b, name) if v is not None and abs(v) < half]
            axis = np.unique(np.r_[-half, cuts, half])
            keep = np.r_[True, np.diff(axis) > 1e-9]
            edges.append(axis[keep])
        centers = [(e[1:] + e[:-1]) / 2 for e in edges]
        return PixelSection(*edges, self._sample(*centers) ** 2, self.curvature, self.axis)

    def _sample(self, x, y):
        n = np.full((len(x), len(y)), self.background)
        for b in self.blocks:
            n[np.ix_(_inside(x, b.x), _inside(y, b.y))] = b.index
        return n

    def average_index(self, x_edges, y_edges):
        """Area-weighted refractive index in each cell of a rectilinear grid."""
        x_edges, y_edges = np.asarray(x_edges, float), np.asarray(y_edges, float)
        grids = []
        for edges, name in ((x_edges, "x"), (y_edges, "y")):
            cuts = [v for b in self.blocks for v in getattr(b, name)
                    if v is not None and edges[0] < v < edges[-1]]
            fine = np.unique(np.r_[edges, cuts])
            owner = np.searchsorted(edges, (fine[1:] + fine[:-1]) / 2) - 1
            weights = np.zeros((len(edges) - 1, len(fine) - 1))
            weights[owner, np.arange(len(owner))] = np.diff(fine) / np.diff(edges)[owner]
            grids.append(((fine[1:] + fine[:-1]) / 2, weights))
        (x, wx), (y, wy) = grids
        return wx @ self._sample(x, y) @ wy.T


def _inside(points, span):
    lo, hi = span
    return (points > (-np.inf if lo is None else lo)) & (points < (np.inf if hi is None else hi))


@dataclass(frozen=True, eq=False)
class PixelSection:
    """Centers are implicit. epsilon[i,j] fills x interval i and y interval j.

    Pass the physical edges, including both outer edges, in micrometers.
    Outside that rectangle the solver uses its homogeneous cladding. A map that
    fills the window continues past it instead.
    curvature and axis are those of CrossSection.
    """

    x_edges: np.ndarray
    y_edges: np.ndarray
    epsilon: np.ndarray
    curvature: float = 0.0
    axis: float = 0.0

    def __post_init__(self):
        for name in ("x_edges", "y_edges", "epsilon"):
            a = np.asarray(getattr(self, name))
            if not np.isrealobj(a) or not np.isfinite(a).all():
                raise ValueError("Maps and coordinates must be finite and real")
            if name != "epsilon" and (a.ndim != 1 or len(a) < 2 or not np.all(np.diff(a) > 0)):
                raise ValueError("Expected increasing edges")
            a = np.array(a, float, copy=True)
            a.setflags(write=False)
            object.__setattr__(self, name, a)
        if self.epsilon.shape != (len(self.x_edges) - 1, len(self.y_edges) - 1) or np.any(
            self.epsilon <= 0
        ):
            raise ValueError("Need positive scalar epsilon on each transverse cell")
