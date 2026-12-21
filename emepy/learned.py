"""Adaptive local surrogate for symmetric Strip operators, with exact fallback."""

from dataclasses import dataclass, asdict
from contextlib import closing
import json
import sqlite3
import numpy as np
from numpy.polynomial import chebyshev as cheb
from .spectral import Strip, modes, cascade


@dataclass(frozen=True)
class Fit:
    degree: int
    operator_error: float
    derivative_error: float


@dataclass(frozen=True)
class LearnedStrip:
    """An immutable fit. Train outside the optimization or JIT region."""

    teacher: Strip
    interval: tuple
    weights: np.ndarray | None
    trials: tuple
    new_samples: int

    @property
    def accepted(self):
        return self.weights is not None

    def operators(self, width, *, derivative=False):
        a, b = self.interval
        if not self.accepted or not a <= width <= b:
            return self.teacher.operators(width, derivative=derivative)
        c = cheb.chebder(self.weights) * 2 / (b - a) if derivative else self.weights
        return tuple(cheb.chebval((2 * width - a - b) / (b - a), c))

    def modes(self, width):
        return modes(*self.operators(width))

    def solve(self, widths, lengths):
        sections = {w: self.modes(w) for w in np.unique(widths)}
        return cascade([sections[w] for w in widths], lengths)

    def operation(self):
        """A registered graph operation with the teacher's transverse basis."""
        from .graph import _StripModes, Operation

        m = self.teacher

        def evaluate(width):
            r = self.modes(width)
            return _StripModes(
                r.beta, r.e, r.h, ("strip", tuple(m.order), tuple(m.box), m.wavelength)
            )

        return Operation(("width",), "modes", evaluate)


def train(strip, interval, path, *, revision, atol=1e-6, derivative_tol=1e-4, max_degree=32):
    """Build a Chebyshev model for P,Q. Double the degree using fresh interleaved tests.

    Each failed validation grid becomes part of the next training set. The
    SQLite database stores only reference values and their exact derivatives.
    Tolerances are absolute maximum entry errors at the validation points.
    """
    if type(strip) is not Strip or not isinstance(revision, str) or not revision.strip():
        raise ValueError("Supply a Strip teacher and explicit revision")
    a, b = map(float, interval)
    if (
        not 0 < a < b < strip.box[0]
        or not np.isfinite([atol, derivative_tol]).all()
        or min(atol, derivative_tol) < 0
        or type(max_degree) is not int
        or max_degree < 4
    ):
        raise ValueError("Invalid interval, tolerances or training budget")
    context = json.dumps(dict(schema=1, revision=revision, teacher=asdict(strip)), sort_keys=True)
    n = (2 * strip.order[0] - 1) * strip.order[1]
    new = 0
    history = []
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS strip_samples (context TEXT, width REAL, values_blob BLOB NOT NULL, PRIMARY KEY(context,width))"
        )

        def sample(w):
            nonlocal new
            row = db.execute(
                "SELECT values_blob FROM strip_samples WHERE context=? AND width=?",
                (context, float(w)),
            ).fetchone()
            if row is not None:
                return np.frombuffer(row[0], dtype="<f8").reshape(2, 2, n, n)
            raw = np.asarray([strip.operators(w), strip.operators(w, derivative=True)])
            if (
                raw.shape != (2, 2, n, n)
                or not np.isrealobj(raw)
                or not np.allclose(raw, raw.swapaxes(-1, -2), rtol=1e-10, atol=1e-10)
            ):
                raise ValueError("Expected real symmetric Strip operators and derivatives")
            t = raw.astype("<f8", copy=False)
            t = (t + t.swapaxes(-1, -2)) / 2
            if not np.isfinite(t).all():
                raise ArithmeticError("Nonfinite training sample")
            db.execute(
                "INSERT OR IGNORE INTO strip_samples VALUES(?,?,?)",
                (context, float(w), t.tobytes()),
            )
            new += 1
            return t

        degree = 4
        while degree <= max_degree:
            points = cheb.chebpts2(2 * degree + 1)
            widths = a + (points + 1) * (b - a) / 2
            data = np.stack([sample(w)[0] for w in widths[::2]])
            weights = cheb.chebfit(points[::2], data.reshape(degree + 1, -1), degree).reshape(
                data.shape
            )
            slope = cheb.chebder(weights) * 2 / (b - a)
            errors = np.zeros(2)
            for x, w in zip(points[1::2], widths[1::2]):
                actual = sample(w)
                estimates = np.stack([cheb.chebval(x, c) for c in (weights, slope)])
                errors = np.maximum(errors, np.max(abs(actual - estimates), axis=(1, 2, 3)))
            history.append(Fit(degree, *map(float, errors)))
            if np.all(errors <= [atol, derivative_tol]):
                weights.setflags(write=False)
                return LearnedStrip(strip, (a, b), weights, tuple(history), new)
            degree *= 2
    return LearnedStrip(strip, (a, b), None, tuple(history), new)
