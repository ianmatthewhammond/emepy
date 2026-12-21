"""Shape coordinates, exact slice averages and fixed-lead port derivatives."""

from dataclasses import dataclass
import numpy as np
from .spectral import sensitivity


@dataclass(frozen=True)
class Taper:
    """Symmetric piecewise linear taper. All dimensions are in micrometers.

    Design coordinates alternate half-width and longitudinal position.
    Lead widths are full widths. The slice boundaries are fixed.
    """

    left: float
    right: float
    length: float
    slices: int

    def __post_init__(self):
        if not isinstance(self.slices, (int, np.integer)) or self.slices < 1:
            raise ValueError("Need a positive integer slice count")
        dims = np.array([self.left, self.right, self.length])
        if not np.isrealobj(dims) or not np.all(np.isfinite(dims) & (dims > 0)):
            raise ValueError("Need finite positive dimensions")

    @classmethod
    def from_region(cls, region):
        """Read endpoints and the uniform z grid of a symmetric DynamicRect2D."""
        from .geometries import DynamicRect2D

        if not isinstance(region, DynamicRect2D) or not region.symmetry:
            raise ValueError("Expected a symmetric DynamicRect2D")
        if not np.allclose(region.grid_z, np.linspace(0, region.length, len(region.grid_z))):
            raise ValueError("Expected uniform slices")
        return cls(
            2 * region.static_vertices_left[1][0],
            2 * region.static_vertices_right[0][0],
            region.length,
            len(region.grid_z) - 1,
        )

    def sample(self, design):
        """Full widths including leads, interior lengths, and interior width Jacobian."""
        p = np.asarray(design)
        if p.ndim != 1 or len(p) % 2 or not np.isrealobj(p) or not np.isfinite(p).all():
            raise ValueError("Expected a flat sequence of finite (x,z) pairs")
        w = np.r_[self.left, 2 * p[::2], self.right]
        z = np.r_[0.0, p[1::2], self.length]
        if np.any(w <= 0) or np.any(np.diff(z) <= 0):
            raise ValueError("Need positive half-widths and ordered interior z coordinates")
        edges = np.linspace(0, self.length, self.slices + 1)
        lengths = np.diff(edges)
        jac = np.zeros((self.slices, 2 * len(w)))
        for j, dz in enumerate(np.diff(z)):
            a = np.maximum(edges[:-1], z[j])
            b = np.minimum(edges[1:], z[j + 1])
            fraction = np.maximum(b - a, 0) / lengths
            right = fraction * ((a + b) / 2 - z[j]) / dz
            left = fraction - right
            slope = (w[j + 1] - w[j]) / dz
            # Boundary terms cancel at shared vertices by continuity.
            jac[:, 2 * j : 2 * j + 4] += np.column_stack(
                [2 * left, -slope * left, 2 * right, -slope * right]
            )
        middle = jac[:, ::2] @ (w / 2)
        return np.r_[self.left, middle, self.right], lengths, jac[:, 2:-2]

    def value_and_grad(self, model, design, *, source=0, target=None):
        """Use a reciprocal section provider with solve and operators methods."""
        widths, lengths, jac = self.sample(design)
        g = sensitivity(model, widths, lengths, source=source, target=target)
        return g.value, jac.T @ g.widths

    def maximize(self, model, design, *, steps=5, step=0.005, backtracks=8, source=0, target=None):
        """Return accepted designs and powers, including the initial point."""
        if (
            not np.isfinite(step)
            or step <= 0
            or any(not isinstance(i, (int, np.integer)) or i < 0 for i in (steps, backtracks))
        ):
            raise ValueError("Expected a positive step and nonnegative iteration counts")
        self.sample(design)
        x = np.array(design, dtype=float)
        value, grad = self.value_and_grad(model, x, source=source, target=target)
        history = [(x.copy(), value)]
        for _ in range(steps):
            norm = np.linalg.norm(grad)
            if not np.isfinite(norm):
                raise ArithmeticError("Nonfinite gradient")
            if norm < 1e-12:
                break
            distance = step
            for _ in range(backtracks + 1):
                trial = x + distance * grad / norm
                try:
                    widths, lengths, _ = self.sample(trial)
                except ValueError:
                    distance *= 0.5
                    continue
                solution = model.solve(widths, lengths)
                row = solution.layers[0].count if target is None else target
                proposed = float(abs(solution.s[row, source]) ** 2)
                if proposed >= value + 1e-4 * distance * norm:
                    x = trial
                    history.append((x.copy(), proposed))
                    break
                distance *= 0.5
            else:
                break
            if len(history) <= steps:
                value, grad = self.value_and_grad(model, x, source=source, target=target)
        return history
