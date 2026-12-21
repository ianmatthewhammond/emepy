"""A persistent active learner for scalar power queries on a graph.

The local interpolation residual is a heuristic, never a bound. This module
runs on the host. Keep it outside differentiable or compiled kernels.
"""

from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3

import numpy as np

from .graph import Graph, Operation, _check


@dataclass(frozen=True)
class Decision:
    value: float
    source: str
    event: int
    uncertainty: float | None = None
    prediction: float | None = None


def _predict(x, samples, span):
    """Linear interpolation, with two local leave-one-out residuals."""
    if len(samples) != 4:
        return None, None
    x0, x1, x2, x3 = (s[0] for s in samples)
    if not x0 < x1 < x < x2 < x3 or x3 - x0 > span:
        return None, None
    y0, y1, y2, y3 = (s[1] for s in samples)
    if min(y0, y1, y2, y3) < 0 or max(y0, y1, y2, y3) > 1:
        return None, None

    def line(q, a, b, r, s):
        return r + (q - a) / (b - a) * (s - r)

    err = max(abs(y1 - line(x1, x0, x2, y0, y2)), abs(y2 - line(x2, x1, x3, y1, y3)))
    return line(x, x1, x2, y1, y2), err


class PowerOracle:
    """Learn a one-dimensional power slice of a deterministic exact graph.

    Revision names the full model and registry used by the caller, including
    any hidden solver settings. Every other scalar input and the graph itself
    partition evidence. Only exact results enter the interpolation table.
    """

    def __init__(
        self, graph: Graph, variable, path, *, revision, atol, span, audit_every=10, ops=None
    ):
        if "exact" in graph.inputs:
            raise ValueError("The name 'exact' is reserved by PowerOracle")
        self._recipe = graph.to_json()
        self._teacher = graph.operation(ops)
        self._names = tuple(graph.inputs)
        if self._teacher.output != "power" or variable not in self._names:
            raise ValueError("Expected one power output and a known input variable")
        if not isinstance(revision, str) or not revision.strip():
            raise ValueError("Identify the exact model revision")
        if not np.isfinite([atol, span]).all() or atol < 0 or span <= 0:
            raise ValueError("Need nonnegative tolerance and positive local span")
        if type(audit_every) is not int or audit_every < 1:
            raise ValueError("Need a positive integer audit interval")
        self._variable = variable
        self._revision = revision
        self._path = Path(path)
        if str(self._path) == ":memory:":
            raise ValueError("Use a persistent SQLite path")
        self.atol = float(atol)
        self.span = float(span)
        self.audit_every = audit_every
        with closing(sqlite3.connect(self._path)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS eme_context(
                    id INTEGER PRIMARY KEY, descriptor TEXT UNIQUE, blocked INTEGER DEFAULT 0,
                    predictions INTEGER DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS eme_sample(
                    context INTEGER, x REAL, y REAL, PRIMARY KEY(context,x)
                );
                CREATE TABLE IF NOT EXISTS eme_event(
                    id INTEGER PRIMARY KEY, context INTEGER, x REAL, value REAL, source TEXT,
                    uncertainty REAL, prediction REAL, atol REAL, span REAL, audit_every INTEGER,
                    created_utc TEXT DEFAULT CURRENT_TIMESTAMP
                );
            """)

    def ask(self, *, exact=False, **values):
        """Request a value and its provenance. exact=True forbids interpolation."""
        if values.keys() != set(self._names):
            raise ValueError(f"Expected inputs {self._names}")
        for name, kind in zip(self._names, self._teacher.inputs):
            v = np.asarray(values[name])
            if v.ndim or v.dtype.kind not in "iuf" or not np.isfinite(v):
                raise ValueError("PowerOracle expects finite real scalar inputs")
            _check(kind, v)
            values[name] = float(v)
        x = values[self._variable]
        key = json.dumps(
            dict(
                schema=1,
                graph=self._recipe,
                revision=self._revision,
                variable=self._variable,
                fixed={k: v for k, v in values.items() if k != self._variable},
            ),
            sort_keys=True,
            allow_nan=False,
        )
        with closing(sqlite3.connect(self._path)) as db, db:
            # Serialize short writes, never a potentially long teacher evaluation.
            db.execute("INSERT OR IGNORE INTO eme_context(descriptor) VALUES (?)", (key,))
            cid, blocked, preds = db.execute(
                "SELECT id,blocked,predictions FROM eme_context WHERE descriptor=?", (key,)
            ).fetchone()
            hit = db.execute(
                "SELECT y FROM eme_sample WHERE context=? AND x=?", (cid, x)
            ).fetchone()
            estimate = err = None
            if hit is not None:
                value, source = hit[0], "cache"
            else:
                if not blocked:
                    lower = db.execute(
                        "SELECT x,y FROM eme_sample WHERE context=? AND x<? ORDER BY x DESC LIMIT 2",
                        (cid, x),
                    ).fetchall()
                    upper = db.execute(
                        "SELECT x,y FROM eme_sample WHERE context=? AND x>? ORDER BY x LIMIT 2",
                        (cid, x),
                    ).fetchall()
                    estimate, err = _predict(x, lower[::-1] + upper, self.span)
                eligible = estimate is not None and err <= self.atol
                if eligible and not exact and preds + 1 < self.audit_every:
                    value, source = estimate, "surrogate"
                    db.execute(
                        "UPDATE eme_context SET predictions=predictions+1 WHERE id=?", (cid,)
                    )
                else:
                    db.commit()
                    value = float(self._teacher.fn(*(values[k] for k in self._names)))
                    db.execute("BEGIN IMMEDIATE")
                    # A concurrent audit may have quarantined this context
                    # or supplied the same exact point while we were solving.
                    blocked = db.execute(
                        "SELECT blocked FROM eme_context WHERE id=?", (cid,)
                    ).fetchone()[0]
                    same = db.execute(
                        "SELECT y FROM eme_sample WHERE context=? AND x=?", (cid, x)
                    ).fetchone()
                    if same is not None:
                        value = same[0]
                    source = "cache" if same is not None else "exact"
                    if blocked:
                        source = "quarantine"
                    elif eligible:
                        blocked = abs(value - estimate) > self.atol or not 0 <= value <= 1
                        source = "audit_failed" if blocked else "audit"
                        db.execute(
                            "UPDATE eme_context SET blocked=?, predictions=0 WHERE id=?",
                            (int(blocked), cid),
                        )
                    db.execute("INSERT OR IGNORE INTO eme_sample VALUES (?,?,?)", (cid, x, value))
            event = db.execute(
                "INSERT INTO eme_event(context,x,value,source,uncertainty,prediction,atol,span,audit_every) VALUES (?,?,?,?,?,?,?,?,?)",
                (cid, x, value, source, err, estimate, self.atol, self.span, self.audit_every),
            ).lastrowid
            return Decision(value, source, event, err, estimate)

    def evidence(self, event):
        """Retrieve one logged decision and the exact model context by event ID."""
        with closing(sqlite3.connect(self._path)) as db:
            db.row_factory = sqlite3.Row
            row = db.execute(
                "SELECT e.*,c.descriptor FROM eme_event e "
                "JOIN eme_context c ON e.context=c.id WHERE e.id=?",
                (event,),
            ).fetchone()
            if row is None:
                raise KeyError(event)
            data = dict(row)
            data["descriptor"] = json.loads(data["descriptor"])
            return data

    def operation(self):
        """Expose the learner as a registered host operation with the teacher's ports."""

        def call(*args):
            return self.ask(**dict(zip(self._names, args, strict=True))).value

        return Operation(self._teacher.inputs, "power", call)
