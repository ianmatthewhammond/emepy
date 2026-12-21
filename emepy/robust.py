"""Worst-corner shape optimization for the compact planar TE0 to TE1 experiment."""

from dataclasses import dataclass, asdict
from functools import lru_cache
from itertools import product
import numpy as np
from scipy.optimize import minimize
from .intervals import IntervalTE
from .element import Experiment, Mesh

TRAIN = tuple(product((1500, 1550, 1600), (-20, 0, 20)))
GRID = tuple(product((1500, 1525, 1550, 1575, 1600), (-20, -10, 0, 10, 20)))


@dataclass(frozen=True)
class Mask:
    rows: tuple
    lengths: tuple

    def __post_init__(self):
        if len(self.rows) != len(self.lengths) or not len(self.rows):
            raise ValueError("Need one axial length per section")
        for row in (*self.rows, self.lengths):
            a = np.asarray(row)
            if a.ndim != 1 or not a.size or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
                raise ValueError("Expected finite real coordinates")
        if (
            any(len(row) % 2 or min(np.diff(row)) <= 0 for row in self.rows)
            or min(self.lengths) <= 0
        ):
            raise ValueError("Need sorted pairs of transverse walls and positive lengths")
        object.__setattr__(self, "rows", tuple(tuple(map(float, r)) for r in self.rows))
        object.__setattr__(self, "lengths", tuple(map(float, self.lengths)))

    def pack(self):
        return np.concatenate((*self.rows, self.lengths))

    def unpack(self, x):
        if np.shape(x) != self.pack().shape:
            raise ValueError("Incompatible topology")
        *rows, lens = np.split(x, np.cumsum(list(map(len, self.rows))))
        return Mask(rows, lens)

    def shifted(self, bias_nm):
        b = bias_nm * 0.0005
        return Mask([np.array(r) + np.tile([-b, b], len(r) // 2) for r in self.rows], self.lengths)


@lru_cache(maxsize=4)
def _solver(wl, bias, mesh):
    return IntervalTE(
        Experiment(wavelength=wl / 1000, left=0.30 + bias / 1000, right=0.58 + bias / 1000), mesh
    )


def _point(task):
    mask, mesh, (wl, b) = task
    physical = mask.shifted(b)
    result = _solver(wl, b, mesh).evaluate(physical.rows, physical.lengths)
    return dict(result, wavelength_nm=wl, bias_nm=b, gradient=result["gradient"].tolist())


def evaluate(mask, mesh=Mesh(12), cases=TRAIN, pool=None):
    jobs = [(mask, mesh, case) for case in cases]
    return list((pool.map if pool else map)(_point, jobs))


def constraints(mask):
    """Return A, b for A x >= b, fixing contact topology during local descent."""
    x = mask.pack()
    n = len(mask.rows)
    eye = np.eye(len(x) + 1)

    def affine(v):
        return eye[-1] * v

    nodes = []
    terms = []

    def require(row, minimum):
        terms.append(row - affine(minimum))

    start = 0
    for row in mask.rows:
        vectors = eye[start : start + len(row)]
        nodes.append(list(zip(vectors[::2], vectors[1::2])))
        require(vectors[0], -0.4)
        require(-vectors[-1], -0.4)
        for l, r in zip(vectors, vectors[1:]):
            require(r - l, 0.1)
        start += len(row)
    for v in eye[start:-1]:
        require(v, 0.08)
    if abs(sum(mask.lengths) - 0.6) > 1e-10:
        raise ValueError("Expected a 600 nm device")
    nodes = [[(affine(-0.15), affine(0.15))], *nodes, [(affine(-0.29), affine(0.29))]]
    adj = {(i, j): set() for i, row in enumerate(nodes) for j, _ in enumerate(row)}
    for i, (lhs, rhs) in enumerate(zip(nodes, nodes[1:])):
        for j, (a, b) in enumerate(lhs):
            for k, (c, d) in enumerate(rhs):
                v, w = (b - c) @ np.r_[x, 1], (d - a) @ np.r_[x, 1]
                if min(v, w) < 0:
                    require(c - b if v < 0 else a - d, 0.03)
                else:
                    strong = min(v, w) >= 0.06 - 1e-9
                    if strong:
                        adj[i, j].add((i + 1, k))
                        adj[i + 1, k].add((i, j))
                    for e in (b - c, d - a):
                        require(e, 0.06 if strong else 0.05)
    visited = set()
    stack = [(0, 0)]
    while stack:
        key = stack.pop()
        if key not in visited:
            visited.add(key)
            stack.extend(adj[key] - visited)
    if len(visited) != len(adj):
        raise ValueError("Disconnected at the minimum allowed overlap")
    mat = np.array(terms)
    A, b = mat[:, :-1], -mat[:, -1]
    if np.min(A @ x - b) < -1e-9:
        raise ValueError("Initial design violates a width, gap, contact or length constraint")
    return A, b


def optimize(mask, *, mesh=Mesh(12), cases=TRAIN, steps=15, pool=None, observe=None):
    """Maximize a lower bound on T with a 2% mean-power tie break."""
    cases = tuple(cases)
    if len(cases) != len(set(cases)):
        raise ValueError("Repeated scenario")
    if not cases or type(steps) is not int or steps < 1:
        raise ValueError("Need training scenarios and a positive step budget")
    A, b = constraints(mask)
    x0 = mask.pack()
    n = len(mask.lengths)
    history = []
    live = {}

    def sample(z):
        x = z[:-1]
        key = tuple(x)
        if key not in live:
            d = mask.unpack(x)
            data = evaluate(d, mesh, cases, pool)
            t = np.array([a["T"] for a in data])
            jac = np.array([a["gradient"] for a in data])
            rec = dict(
                mask=asdict(d),
                samples=data,
                worst=float(t.min()),
                mean=float(t.mean()),
                feasible=bool(
                    min(A @ x - b) >= -1e-9
                    and abs(sum(d.lengths) - 0.6) <= 1e-10
                    and all(
                        a["gain"] <= 1.00001 and a["reciprocity"] <= 1e-8 and a["ports"] == (2, 3)
                        for a in data
                    )
                ),
            )
            live[key] = (t, jac)
            history.append(rec)
            if observe is not None:
                from copy import deepcopy

                observe(deepcopy(rec))
        return live[key]

    def merit(z):
        t, j = sample(z)
        return -z[-1] - 0.02 * t.mean(), np.r_[-0.02 * j.mean(axis=0), -1]

    def residual(z):
        return np.r_[sample(z)[0] - z[-1], A @ z[:-1] - b]

    def derivative(z):
        j = sample(z)[1]
        return np.vstack([np.c_[j, -np.ones(len(j))], np.c_[A, np.zeros(len(b))]])

    start = np.r_[x0, 0.0]
    start[-1] = sample(start)[0].min()
    ax = np.zeros_like(start)
    ax[-n - 1 : -1] = 1
    result = minimize(
        merit,
        start,
        method="SLSQP",
        jac=True,
        constraints=[
            dict(type="ineq", fun=residual, jac=derivative),
            dict(type="eq", fun=lambda z: ax @ z - 0.6, jac=lambda z: ax),
        ],
        options=dict(maxiter=steps, ftol=1e-8),
    )
    feasible = [i for i, r in enumerate(history) if r["feasible"]]
    if not feasible:
        raise ArithmeticError("No feasible samples with reliable guided ports")
    index = max(feasible, key=lambda i: (history[i]["worst"], history[i]["mean"]))
    return dict(
        index=index,
        mask=history[index]["mask"],
        status=result.message,
        iterations=int(result.nit),
        history=history,
    )


def snap_nm(mask):
    """Round onto a 1 nm grid, keeping exact total length via largest remainders."""
    A, b = constraints(mask)
    lengths = np.array(mask.lengths) * 1000
    ticks = np.floor(lengths + 1e-8).astype(int)
    remaining = 600 - int(ticks.sum())
    ticks[np.argsort(ticks - lengths, kind="stable")[:remaining]] += 1
    rows = [np.floor(np.asarray(r) * 1000 + 0.5 + 1e-8) / 1000 for r in mask.rows]
    result = Mask(rows, ticks / 1000)
    constraints(result)
    if min(A @ result.pack() - b) < -1e-9:
        raise ValueError("Rounding changes the rail contact constraints")
    return result


def summarize(samples, cases=TRAIN):
    """Validate the complete case set and return the sampled worst TE1 power."""
    values = {}
    for r in samples:
        key = (r["wavelength_nm"], r["bias_nm"])
        if key in values:
            raise ValueError("Repeated scenario")
        v = np.array([r[k] for k in ("T", "T0", "R", "gain", "reciprocity")])
        if (
            not np.isfinite(v).all()
            or min(v) < 0
            or r["gain"] > 1.00001
            or r["T"] + r["T0"] + r["R"] > 1.00001
            or r["reciprocity"] > 1e-8
            or tuple(r["ports"]) != (2, 3)
        ):
            raise ArithmeticError(f"Unresolved scattering at {key}")
        values[key] = float(r["T"])
    if not values or set(values) != set(cases) or len(values) != len(cases):
        raise ValueError("Incomplete scenario grid")
    worst = min(values, key=values.get)
    return dict(
        worst=values[worst],
        corner=worst,
        mean=float(np.mean(list(values.values()))),
        peak=max(values.values()),
        nominal=values.get((1550, 0)),
    )
