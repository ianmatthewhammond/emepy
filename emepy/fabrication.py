"""Local checks on a binary tile mask, before foundry-specific verification."""

from dataclasses import asdict, dataclass
from itertools import combinations

import numpy as np
from scipy.ndimage import label

from .blueprint import Blueprint


@dataclass(frozen=True)
class TileRules:
    """Require minimum pitches and a single face-connected core touching both leads."""

    span: float = 0.8
    leads: tuple[float, float] = (0.3, 0.58)
    minimum: float = 0.1

    def __post_init__(self):
        v = np.asarray([self.span, self.minimum, *self.leads])
        if v.shape != (4,) or v.dtype.kind not in "iuf" or not np.all(np.isfinite(v) & (v > 0)):
            raise ValueError("Expected positive finite span, minimum, and two lead widths")
        if max(self.leads) > self.span:
            raise ValueError("Leads must fit within span")
        object.__setattr__(self, "leads", tuple(map(float, self.leads)))
        object.__setattr__(self, "span", float(self.span))
        object.__setattr__(self, "minimum", float(self.minimum))

    def config(self):
        return asdict(self)

    def report(self, plan: Blueprint):
        if plan.kind != "density" or not np.all((plan.x == 0) | (plan.x == 1)):
            raise ValueError("Expected binary density tiles")
        a = np.array(plan.rows, dtype=bool)
        n = a.shape[1]
        pitch = self.span / n
        corners = (
            (a[1:, 1:] == a[:-1, :-1]) & (a[1:, :-1] == a[:-1, 1:]) & (a[1:, 1:] != a[1:, :-1])
        )
        _, components = label(a)
        x = (np.arange(n + 1) - n / 2) * pitch
        tol = 16 * np.finfo(float).eps * self.span
        contacts = []
        for row, width in zip((a[0], a[-1]), self.leads):
            overlap = np.minimum(x[1:], width / 2) - np.maximum(x[:-1], -width / 2)
            contacts.append(bool(np.any(row & (overlap > tol))))
        size = min(pitch, min(plan.lengths))
        return dict(
            corners=int(corners.sum()),
            components=int(components),
            contacts=contacts,
            pitch=size,
            passed=bool(
                components == 1
                and not corners.any()
                and all(contacts)
                and size + tol >= self.minimum
            ),
        )

    def __call__(self, plan: Blueprint):
        return self.report(plan)["passed"]

    def repairs(self, plan: Blueprint, *, flips=2, checks=2048):
        """Yield feasible masks at the first feasible Hamming distance.

        The optional check budget bounds enumeration of off-seed masks.
        Reaching it may truncate or miss the nearest feasible shell.
        """
        if any(type(i) is not int or i < 0 for i in (flips, checks)):
            raise ValueError("Expected nonnegative integer budgets")
        if self(plan):
            yield plan
            return
        x = plan.x
        for count in range(1, min(flips, len(x)) + 1):
            found = False
            for indices in combinations(range(len(x)), count):
                if checks == 0:
                    return
                checks -= 1
                candidate = x.copy()
                candidate[list(indices)] = 1 - candidate[list(indices)]
                trial = plan.with_x(candidate)
                if self(trial):
                    found = True
                    yield trial
            if found:
                return
