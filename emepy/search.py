"""Deterministic structural proposals and box-constrained inverse design."""

from dataclasses import asdict, dataclass

import numpy as np

from .blueprint import Blueprint


def _real(value, shape, name):
    v = np.asarray(value)
    if v.shape != shape or v.dtype.kind not in "fiu":
        raise ValueError(f"Expected finite real {name} with shape {shape}")
    v = np.asarray(v, dtype=float)
    if not np.isfinite(v).all():
        raise ValueError(f"Expected finite real {name} with shape {shape}")
    return v.copy()


def _sample(candidate, evaluate):
    loss, grad = evaluate(candidate)
    return float(_real(loss, (), "loss")), _real(grad, candidate.x.shape, "gradient")


def _toggle(plan):
    """Break mirror symmetry at the most ambiguous off-center tile."""
    rows = np.array(plan.rows)
    i = int(np.argmax(plan.lengths))
    scores = np.abs(rows[i] - 0.5)
    if len(scores) > 1 and len(scores) % 2:
        scores[len(scores) // 2] = np.inf
    j = int(np.argmin(scores))
    rows[i, j] = float(rows[i, j] < 0.5)
    return f"toggle tile {i},{j}", plan.replace(rows=rows)


@dataclass(frozen=True, kw_only=True)
class Search:
    """Minimize a scalar loss by alternating geometry edits and local solves.

    Distances use the same units as the blueprint. A shape row is a centered
    full width. A density row covers the centered span with equal tiles.
    The policy has no hidden state. Feed it comparable losses, including the
    starting design and any previous accepted or rejected candidates.
    """

    steps: int = 4
    backtracks: int = 3
    step: float = 0.08
    gtol: float = 1e-12
    min_length: float = 0.1
    max_sections: int = 12
    widths: tuple[float, float] = (0.22, 0.66)
    leads: tuple[float, float] = (0.3, 0.58)
    span: float = 0.8
    tiles: int = 8
    batch: int = 3

    def __post_init__(self):
        for key in ("steps", "backtracks", "max_sections", "tiles", "batch"):
            v = getattr(self, key)
            if (
                isinstance(v, bool)
                or not isinstance(v, (int, np.integer))
                or v < (0 if key in ("steps", "backtracks") else 1)
            ):
                raise ValueError(f"Invalid count {key}")
            object.__setattr__(self, key, int(v))
        for key in ("step", "min_length", "span"):
            v = float(_real(getattr(self, key), (), key))
            if v <= 0:
                raise ValueError(f"Expected positive {key}")
            object.__setattr__(self, key, v)
        tol = float(_real(self.gtol, (), "gtol"))
        if tol < 0:
            raise ValueError("Expected nonnegative gtol")
        object.__setattr__(self, "gtol", tol)
        for key in ("widths", "leads"):
            v = _real(getattr(self, key), (2,), key)
            if np.min(v) <= 0 or np.max(v) > self.span:
                raise ValueError(f"{key} must fit within the span")
            object.__setattr__(self, key, tuple(map(float, v)))
        if self.widths[0] >= self.widths[1] or self.step > 1:
            raise ValueError("Expected increasing width bounds and step <= 1")

    def config(self):
        """JSON-compatible policy settings, suitable for Search(**config)."""
        return asdict(self)

    def _box(self, plan):
        return self.widths if plan.kind == "shape" else (0.0, 1.0)

    def validate(self, plan: Blueprint):
        """Check a blueprint against this search space before executing it."""
        n = len(plan.lengths)
        if n > self.max_sections or min(plan.lengths) < self.min_length:
            raise ValueError("Invalid section count or section shorter than min_length")
        if plan.kind == "density" and len(plan.rows[0]) != self.tiles:
            raise ValueError("Density tile count does not match the search space")
        lo, hi = self._box(plan)
        if np.any((plan.x < lo) | (plan.x > hi)):
            raise ValueError("Design outside search bounds")

    def _tiles(self, w):
        # Work in tile units so opposite edges receive exactly equal fills.
        edges = np.arange(self.tiles + 1) - self.tiles / 2
        half = w * self.tiles / (2 * self.span)
        fill = np.minimum(half, edges[1:]) - np.maximum(-half, edges[:-1])
        return np.clip(np.round(fill, 14), 0, 1)

    def density(self, plan: Blueprint):
        """Rasterize centered widths into equal tiles by area fraction."""
        self.validate(plan)
        if plan.kind == "density":
            return plan
        return plan.replace(kind="density", rows=[self._tiles(w) for w in plan.x])

    def project(self, plan: Blueprint, threshold=0.5):
        """Return a new binary candidate. Re-evaluate after projection."""
        threshold = float(_real(threshold, (), "threshold"))
        if not 0 < threshold < 1:
            raise ValueError("Expected a threshold strictly between zero and one")
        p = self.density(plan)
        return p.with_x((p.x >= threshold).astype(float))

    def _edits(self, p):
        lo, hi = self._box(p)
        a, d = np.asarray(p.rows), np.asarray(p.lengths)
        if p.kind == "shape":
            ends = np.clip(np.array(self.leads)[:, None], lo, hi)
        else:
            ends = np.array([self._tiles(w) for w in self.leads])
        padded = np.vstack([ends[0], a, ends[1]])
        jumps = np.linalg.norm(np.diff(padded, axis=0), axis=1)

        # Put extra controls next to a large discontinuity. Blend towards
        # each neighbour so the two new sections need not share a gradient.
        if len(d) < self.max_sections:
            priority = d * (jumps[:-1] + jumps[1:])
            for i in np.argsort(-priority, kind="stable"):
                if d[i] < 2 * self.min_length:
                    continue
                left, right = np.clip(0.75 * a[i] + 0.25 * padded[[i, i + 2]], lo, hi)
                rows = np.vstack([a[:i], left, right, a[i + 1 :]])
                for ratio in (0.5, 0.4, 0.6):
                    cut = d[i] * ratio
                    if min(cut, d[i] - cut) >= self.min_length:
                        lengths = np.r_[d[:i], cut, d[i] - cut, d[i + 1 :]]
                        yield "split", f"split section {i} at {ratio:.0%}", p.replace(
                            rows=rows, lengths=lengths
                        )

        if p.kind == "shape":
            yield "convert", "release centered walls into density tiles", self.density(p)
        else:
            widths = np.clip(a.mean(axis=1) * self.span, *self.widths)
            yield "convert", "collapse density into centered widths", p.replace(
                kind="shape", rows=widths[:, None]
            )
            yield "project", "threshold relaxed material", self.project(p)
            yield "toggle", *_toggle(p)

        # Merge nearly identical sections while preserving integrated volume.
        for i in np.argsort(jumps[1:-1], kind="stable"):
            z = d[i] + d[i + 1]
            merged = np.average(a[i : i + 2], weights=d[i : i + 2], axis=0)
            yield "merge", f"merge sections {i} and {i+1}", p.replace(
                rows=np.vstack([a[:i], np.clip(merged, lo, hi), a[i + 2 :]]),
                lengths=np.r_[d[:i], z, d[i + 2 :]],
            )
        for i in np.argsort(-jumps[1:-1], kind="stable"):
            for donor, receiver in ((i, i + 1), (i + 1, i)):
                move = (d[donor] - self.min_length) / 2
                if move > 0:
                    lengths = d.copy()
                    lengths[donor] -= move
                    lengths[receiver] += move
                    yield "shift", f"shift boundary after section {i}", p.replace(lengths=lengths)
        t = (d.cumsum() - d / 2) / d.sum()
        restart = ends[0] + t[:, None] * (ends[1] - ends[0])
        yield "restart", "restart on a linear taper", p.replace(rows=np.clip(restart, lo, hi))

    def propose(self, history, *, attempted=()):
        """Rank edits from low-loss parents, preferring fresh layouts.

        History stores (Blueprint, loss) pairs for the same problem. A batch
        contains at most one edit of each category per parent on its first
        pass. A second pass permits variants if the first pass falls short.
        """
        ranked = []
        for p, loss in history:
            self.validate(p)
            if not ranked:
                total = sum(p.lengths)
            elif not np.isclose(sum(p.lengths), total, rtol=1e-12, atol=0):
                raise ValueError("History changes total length")
            ranked.append((p, float(_real(loss, (), "loss"))))
        if not ranked:
            raise ValueError("Expected a starting blueprint and loss")
        stalled = len(ranked) > self.batch and (
            min(l for _, l in ranked[-self.batch :]) >= min(l for _, l in ranked[: -self.batch])
        )
        ranked.sort(key=lambda pair: pair[1])

        def layout(p):
            return p.kind, tuple(round(l, 14) for l in p.lengths)

        def key(p):
            return layout(p), tuple(p.x.round(14))

        seen = {key(p) for p, _ in ranked}
        seen.update(key(p) for p in attempted)
        layouts = {layout(p) for p, _ in ranked}
        chosen = []
        # A symmetry-constrained optimum can have an exactly zero gradient
        # even in the larger space. After a failed batch, try a one-sided edit.
        if stalled:
            for p, _ in ranked:
                if p.kind == "density":
                    reason, trial = _toggle(p)
                    if key(trial) not in seen:
                        chosen.append((f"stalled batch, {reason}", trial))
                        seen.add(key(trial))
                        break
            if len(chosen) == self.batch:
                return chosen
        for variants in (False, True):
            for p, _ in ranked:
                edits = sorted(self._edits(p), key=lambda item: layout(item[2]) in layouts)
                categories = set()
                for category, reason, proposal in edits:
                    if key(proposal) in seen or (not variants and category in categories):
                        continue
                    self.validate(proposal)
                    categories.add(category)
                    seen.add(key(proposal))
                    chosen.append((reason, proposal))
                    if len(chosen) == self.batch:
                        return chosen
        return chosen

    def iterate(self, plan: Blueprint, evaluate):
        """Yield the starting point and strictly decreasing accepted iterates.

        evaluate(plan) returns (loss, gradient) in flat plan.x coordinates.
        A line search consumes at most backtracks + 1 trials per step.
        Invalid responses and solver exceptions propagate to the caller.
        """
        self.validate(plan)

        lo, hi = self._box(plan)
        loss, grad = _sample(plan, evaluate)
        yield plan, loss
        radius = self.step * (hi - lo)
        for _ in range(self.steps):
            x = plan.x
            free = np.where(((x <= lo) & (grad > 0)) | ((x >= hi) & (grad < 0)), 0, grad)
            scale = np.max(np.abs(free))
            if scale <= self.gtol:
                break
            direction = -free / scale
            for _ in range(self.backtracks + 1):
                y = np.clip(x + radius * direction, lo, hi)
                if np.array_equal(x, y):
                    return
                trial = plan.with_x(y)
                value, gradient = _sample(trial, evaluate)
                if value < loss and value <= loss + 1e-4 * (grad @ (y - x)):
                    plan, loss, grad = trial, value, gradient
                    yield plan, loss
                    radius = min(2 * radius, self.step * (hi - lo))
                    break
                radius *= 0.5
            else:
                break

    def optimize(self, plan: Blueprint, evaluate):
        """Return the best local design and its accepted history including seed loss."""
        accepted = []
        for plan, loss in self.iterate(plan, evaluate):
            accepted.append(loss)
        return plan, tuple(accepted)

    def polish(self, plan: Blueprint, evaluate, *, trials=8, threshold=0.5, feasible=None):
        """Improve a thresholded candidate with up to trials one-tile flips.

        The adjoint orders trials. Only exact improvements are accepted.
        The returned loss history begins with the binary projection.
        """
        if type(trials) is not int or trials < 0:
            raise ValueError("Expected a nonnegative integer trial budget")
        best = self.project(plan, threshold)
        if feasible is not None and not feasible(best):
            raise ValueError("Projected mask violates constraints")
        loss, grad = _sample(best, evaluate)
        accepted = [loss]
        seen = {best}
        for _ in range(trials):
            x = best.x
            for i in np.argsort(grad * (1 - 2 * x), kind="stable"):
                y = x.copy()
                y[i] = 1 - y[i]
                candidate = best.with_x(y)
                if candidate not in seen and (feasible is None or feasible(candidate)):
                    break
            else:
                break
            seen.add(candidate)
            value, gradient = _sample(candidate, evaluate)
            if value < loss:
                best, loss, grad = candidate, value, gradient
                accepted.append(loss)
        return best, tuple(accepted)
