"""Bounded ask/run design campaigns with a separate numerical acceptance policy."""

from dataclasses import asdict, dataclass, replace
import json
import sqlite3
from time import time

import numpy as np

from . import __version__
from .blueprint import Blueprint
from .experiment import Evaluator, Experiment, Fundamental, Mesh
from .search import Search


def _json(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class Limits:
    power: float = 1e-4
    gradient: float = 0.003
    gain: float = 1e-5
    reciprocity: float = 1e-8

    def __post_init__(self):
        if not all(np.isfinite(v) and v >= 0 for v in vars(self).values()):
            raise ValueError("Need finite nonnegative tolerances")

    def check(self, estimates):
        """Check every stage for gain. Compare the two finest grids for convergence."""
        if len(estimates) < 2:
            raise ValueError("Need at least two validation grids")
        flags = []
        a, b = estimates[-2:]
        if any(r.ports != b.ports for r in estimates):
            flags.append("port count")
        if any(r.max_power > 1 + self.gain for r in estimates):
            flags.append("gain")
        if any(r.reciprocity > self.reciprocity for r in estimates):
            flags.append("reciprocity")
        for k in ("loss", "transmission", "reflection"):
            if abs(getattr(a, k) - getattr(b, k)) > self.power:
                flags.append(k)
        if np.max(np.abs(np.subtract(a.gradient, b.gradient))) > self.gradient:
            flags.append("gradient")
        return flags


class Campaign:
    """One immutable problem per ledger. One coordinator writes completed trials.

    The default policy proposes changes from search-grid results. Only separate
    confirmation grids select winners. A relaxed design never wins a binary task.
    """

    def __init__(
        self,
        seed,
        *,
        path=":memory:",
        search=Search(),
        spec=Experiment(),
        objective=Fundamental(),
        meshes=(Mesh(12), Mesh(20, cells=7), Mesh(28, cells=7)),
        limits=Limits(),
        revision=__version__,
        budget=24,
        specialize=True,
        tile_rules=None,
    ):
        search.validate(seed)
        if (spec.left, spec.right) != search.leads or spec.span != search.span:
            raise ValueError("Policy and physical domain must agree")
        if type(budget) is not int or budget < 1 or not isinstance(revision, str) or not revision:
            raise ValueError("Need a positive trial budget and a revision")
        if len(meshes) < 3 or any(
            a.elements / a.extent >= b.elements / b.extent for a, b in zip(meshes, meshes[1:])
        ):
            raise ValueError("Use a search grid and two finer validation grids")
        self.seed, self.search, self.limits, self.budget = seed, search, limits, budget
        self.models = tuple(Evaluator(spec, m, objective) for m in meshes)
        fine = meshes[-1]
        # Keep the transverse node pitch and PML cell size fixed, extend the
        # physical window by two elements on each side and the PML by two.
        wider = replace(
            fine,
            elements=fine.elements + 4,
            extent=fine.extent * (fine.elements + 4) / fine.elements,
            padding=fine.padding * (fine.cells + 2) / fine.cells,
            cells=fine.cells + 2,
        )
        self.boundary = Evaluator(spec, wider, objective)
        self.tile_rules = tile_rules
        if tile_rules and (tile_rules.span != spec.span or tile_rules.leads != search.leads):
            raise ValueError("Tile rules must match the experiment")
        self.fast = None
        if specialize and type(objective) is Fundamental and meshes[0].elements % 2 == 0:
            self.fast = Evaluator(spec, meshes[0], objective, even=True)
        self._context = _json(
            dict(
                schema=2,
                boundary=self.boundary.config(),
                fast=self.fast is not None,
                rules=tile_rules.config() if tile_rules else None,
                package=__version__,
                revision=revision,
                seed=seed.data(),
                search=search.config(),
                limits=asdict(limits),
                budget=budget,
                models=[m.config() for m in self.models],
            )
        )
        self._db = sqlite3.connect(path)
        try:
            with self._db:
                self._db.execute(
                    "CREATE TABLE IF NOT EXISTS context (id INTEGER PRIMARY KEY, value TEXT)"
                )
                self._db.execute(
                    "CREATE TABLE IF NOT EXISTS trials (id INTEGER PRIMARY KEY, value TEXT)"
                )
                self._db.execute("INSERT OR IGNORE INTO context VALUES(1,?)", (self._context,))
                if (
                    self._db.execute("SELECT value FROM context WHERE id=1").fetchone()[0]
                    != self._context
                ):
                    raise ValueError("Incompatible campaign context")
            if not self.records:
                self.submit("seed", seed, action="measure")
        except Exception:
            self.close()
            raise

    def close(self):
        self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def records(self):
        return [json.loads(v) for v, in self._db.execute("SELECT value FROM trials ORDER BY id")]

    def export(self):
        return dict(context=json.loads(self._context), trials=self.records)

    def ask(self):
        records = self.records
        history = [
            (Blueprint(**r["design"]), r["estimates"][0]["loss"])
            for r in records
            if r["estimates"]
            and not {flag.removeprefix("domain ") for flag in r["flags"]}.intersection(
                ("gain", "reciprocity", "port count", "specialization", "seed ports")
            )
        ]
        if not history:
            return []
        attempted = [
            Blueprint(**d)
            for r in records
            for d in (r["initial"], r["design"], *(v["design"] for v in r["probes"]))
        ]
        return self.search.propose(history, attempted=attempted)[: self.budget - len(records)]

    def submit(self, reason, device, *, action="optimize", observe=None, parent=None):
        """Run one bounded trial. A callback returning False stops local descent."""
        records = self.records
        index = len(records)
        if index >= self.budget:
            raise RuntimeError("Trial budget exhausted")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Supply a reason for this change")
        if parent is not None and (type(parent) is not int or not 0 <= parent < index):
            raise ValueError("Unknown parent trial")
        self.search.validate(device)
        if not np.isclose(sum(device.lengths), sum(self.seed.lengths), atol=0, rtol=1e-12):
            raise ValueError("Edit changes the design footprint")
        if action not in ("optimize", "measure", "binary"):
            raise ValueError("Unknown action")
        started = time()
        seen = {}
        try:
            result = self._compute(device, action, observe, seen, records)
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
            if not records:
                raise
            result = dict(
                design=device.data(),
                estimates=[],
                flags=["failed:" + type(exc).__name__],
                error=str(exc),
                accepted=[],
                geometry=None,
                relaxed=False,
                even=False,
                boundary=None,
            )
        trial = dict(
            id=index,
            based_on=len(records),
            parent=parent,
            reason=reason,
            action=action,
            started=started,
            initial=device.data(),
            seconds=time() - started,
            graph=json.loads(self.models[0].recipe(device).to_json()),
            probes=[dict(design=d.data(), loss=r.loss) for d, r in seen.items()],
            **result,
        )
        payload = _json(trial)
        with self._db:
            self._db.execute("INSERT INTO trials VALUES(?,?)", (index, payload))
        return json.loads(payload)

    def _compute(self, device, action, observe, seen, records):
        model = (
            self.fast
            if device.kind == "shape" and action == "optimize" and self.fast
            else self.models[0]
        )

        def evaluate(d):
            if d not in seen:
                seen[d] = model(d)
            r = seen[d]
            return r.loss, r.gradient

        accepted = []
        best = device
        if action == "optimize":
            for best, loss in self.search.iterate(device, evaluate):
                accepted.append(loss)
                if observe is not None and observe(best, seen[best]) is False:
                    break
        elif action == "binary":
            if self.tile_rules:
                projected = self.search.project(device)
                repaired = next(self.tile_rules.repairs(projected), None)
                if repaired is None:
                    raise ValueError("No feasible repair within the tile budget")
                device = repaired
            best, accepted = self.search.polish(device, evaluate, feasible=self.tile_rules)
        elif action == "measure":
            accepted = [evaluate(best)[0]]
        else:
            raise ValueError("Unknown action")
        # Re-evaluate the complete exterior, including omitted odd channels.
        full = self.models[0](best) if model is self.fast else seen[best]
        estimates = [full] + [m(best) for m in self.models[1:]]
        flags = self.limits.check(estimates)
        outer = self.boundary(best)
        for flag in self.limits.check([estimates[-1], outer]):
            if flag not in flags:
                flags.append("domain " + flag)
        if records and list(estimates[-1].ports) != records[0]["estimates"][-1]["ports"]:
            flags.append("seed ports")
        relaxed = best.kind == "density" and bool(np.any((best.x != 0) & (best.x != 1)))
        if model is self.fast and (
            abs(seen[best].loss - full.loss) > 1e-8
            or np.max(abs(np.subtract(seen[best].gradient, full.gradient))) > 1e-8
        ):
            flags.append("specialization")
        geometry = None
        if self.tile_rules and best.kind == "density" and not relaxed:
            geometry = self.tile_rules.report(best)
            if not geometry["passed"]:
                flags.append("tile rules")
        return dict(
            geometry=geometry,
            even=model is self.fast,
            design=best.data(),
            relaxed=relaxed,
            accepted=accepted,
            flags=flags,
            boundary=outer.data(),
            estimates=[r.data() for r in estimates],
        )

    def run(self, rounds, *, policy=None, observe=None, finalize=None):
        """Yield a completed record after each proposal. Policies can inspect the ledger."""
        if type(rounds) is not int or rounds < 0:
            raise ValueError("Expected a nonnegative round count")
        for _ in range(rounds):
            if len(self.records) >= self.budget:
                break
            proposals = self.ask() if policy is None else policy(self.export())
            for i, (reason, device) in enumerate(proposals):
                if i >= self.search.batch or len(self.records) >= self.budget:
                    break
                binary = device.kind == "density" and np.all((device.x == 0) | (device.x == 1))
                yield self.submit(
                    reason, device, action="binary" if binary else "optimize", observe=observe
                )
        # A constrained run gets a discrete finishing pass, provided a trial
        # remains. The projection must be solved again after any repair.
        if rounds and (finalize if finalize is not None else self.tile_rules is not None):
            records = self.records
            finished = {r["parent"] for r in records if r["action"] == "binary"}
            eligible = [
                r for r in records if r["relaxed"] and not r["flags"] and r["id"] not in finished
            ]
            if len(records) < self.budget and eligible:
                parent = min(eligible, key=lambda r: r["estimates"][-1]["loss"])
                yield self.submit(
                    "finish relaxed tiles",
                    Blueprint(**parent["design"]),
                    parent=parent["id"],
                    action="binary",
                )

    def best(self, *, allow_relaxed=False):
        """Numerically eligible only. Independent experimental validation is separate."""
        options = [
            r for r in self.records if not r["flags"] and (allow_relaxed or not r["relaxed"])
        ]
        return min(options, key=lambda r: r["estimates"][-1]["loss"], default=None)
