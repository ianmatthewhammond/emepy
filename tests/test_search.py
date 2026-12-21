"""Search contracts, structural feedback, local adjoints and a parity barrier."""

import json
import numpy as np
import pytest

from emepy.blueprint import Blueprint
from emepy.element import Mesh
from emepy.experiment import Evaluator
from emepy.fabrication import TileRules
from emepy.search import Search
from emepy.targets import ModeTarget

pytestmark = pytest.mark.fast
seed = Blueprint("shape", [[0.44]], [0.6])


def test_policy_configuration_and_rejections():
    policy = Search(tiles=np.int64(5), widths=[0.28, 0.68])
    assert Search(**json.loads(json.dumps(policy.config()))) == policy
    for kw in (
        dict(tiles=0),
        dict(min_length=0),
        dict(widths=(0.5, 0.2)),
        dict(leads=(0.2, 2)),
        dict(steps=False),
        dict(step=1.1),
        dict(batch=1.1),
        dict(span=np.inf),
        dict(gtol=-1),
    ):
        with pytest.raises(ValueError):
            Search(**kw)
    for invalid in [
        seed.with_x([0.24]),
        seed.replace(lengths=[0.08]),
        Blueprint("density", [[0.1, 0.8]], [0.6]),
    ]:
        with pytest.raises(ValueError):
            policy.validate(invalid)
    for history in ([], [(seed, np.nan)], [(seed, 1), (seed.replace(lengths=[0.61]), 0)]):
        with pytest.raises(ValueError):
            policy.propose(history)
    with pytest.raises(ValueError):
        policy.project(seed, 0)


def test_rasterization_and_projection_ties():
    for count in (1, 5, 8):
        policy = Search(tiles=count)
        for w in (0.22, 0.3, 0.44, 0.5, 0.66):
            p = seed.with_x([w])
            d = policy.density(p)
            np.testing.assert_array_equal(d.x, d.x[::-1])
            assert d.x.mean() * policy.span == pytest.approx(w, abs=1e-13)
            binary = policy.project(p)
            assert binary == policy.project(binary)
            np.testing.assert_array_equal(binary.x, binary.x[::-1])
    assert Search().project(seed.with_x([0.3])).x.sum() == 4


def test_bounded_structural_edits():
    p = Blueprint("shape", [[0.22], [0.4], [0.66]], [0.3, 0.1, 0.2])
    s = Search(batch=40, max_sections=4)
    for plan in (p, s.density(p)):
        edits = s.propose([(plan, 1)])
        assert len({trial for _, trial in edits}) == len(edits)
        assert {"split", "merge", "shift"}.issubset(reason.split()[0] for reason, _ in edits)
        for reason, trial in edits:
            s.validate(trial)
            assert trial != plan
            assert sum(trial.lengths) == pytest.approx(0.6)
            if reason.startswith("merge"):
                np.testing.assert_allclose(
                    np.asarray(trial.lengths) @ trial.rows, np.asarray(plan.lengths) @ plan.rows
                )
    assert len(Search(max_sections=1).propose([(seed, 1)])) == 1


def test_feedback_and_stall():
    s = Search(batch=2)
    split, density = (p for _, p in s.propose([(seed, 1)]))
    assert len(split.rows) == 2 and density.kind == "density"
    assert s.propose([(seed, 1), (split, 0.5), (density, 1)])[0][1].kind == "shape"
    assert s.propose([(seed, 1), (split, 1), (density, 0.5)])[0][1].kind == "density"
    history = [(seed, 1), (split, 1), (density, 1)]
    label, p = s.propose(history)[0]
    assert label.startswith("stalled")
    assert np.sum(density.x != p.x) == 1
    assert (label, p) == s.propose(history)[0]


def test_projected_gradient_and_budget():
    s = Search(steps=9, step=1.0, backtracks=6)
    plan = Blueprint("shape", [[0.22], [0.44]], [0.1, 0.5])
    calls = []

    def objective(p):
        calls.append(p)
        residual = p.x - [0.1, 0.51]
        return residual @ residual, 2 * residual

    best, hist = s.optimize(plan, objective)
    assert best.x[0] == 0.22 and abs(best.x[1] - 0.51) < 0.005
    assert (np.diff(hist) < 0).all()
    assert len(hist) < len(calls) <= 1 + s.steps * (1 + s.backtracks)
    assert [p for p, _ in s.iterate(plan, objective)][-1] == best
    assert Search(steps=0).optimize(plan, objective)[0] == plan
    assert s.optimize(seed, lambda p: (1, [1e-15])) == (seed, (1,))
    assert Search(backtracks=0).optimize(seed, lambda p: (1, [1])) == (seed, (1,))


def test_nonfinite_and_wrong_gradients_fail_closed():
    for invalid in ((np.inf, [1]), (1, [np.nan]), (1, [[3]]), (1, [1j]), ([1], [1])):
        with pytest.raises(ValueError):
            Search().optimize(seed, lambda p: invalid)

    def failed(plan):
        raise ArithmeticError("failed simulation")

    with pytest.raises(ArithmeticError):
        Search().optimize(seed, failed)


def test_binary_polish_verifies_every_move():
    s = Search(tiles=3)
    p = Blueprint("density", [[0.0, 0.0, 0.0]], [0.6])
    seen = []

    def misranked(p):
        seen.append(p)
        return p.x @ [4, -1, 2], [-5, -1, 1]

    best, losses = s.polish(p, misranked, trials=2)
    assert len(set(seen)) == len(seen) == 3
    assert losses == (0, -1) and tuple(best.x) == (0, 1, 0)
    with pytest.raises(ValueError):
        s.polish(p, misranked, trials=-1)


def test_tile_rules_and_constraint_filter():
    rules = TileRules()
    s = Search(tiles=3)
    p = Blueprint("density", [[1, 0, 0], [0, 1, 0]], [0.2, 0.1])
    assert rules.report(p)["corners"] == 1 and rules.report(p)["components"] == 2
    clean = p.replace(rows=[[0, 1, 0], [0, 1, 0]])
    assert rules(clean)
    assert not rules(clean.replace(lengths=[0.09, 0.11]))
    assert not rules(clean.replace(rows=[[0, 0, 0], [1, 0, 0]]))
    assert not rules(Blueprint("density", [[1] * 10], [0.1]))
    assert list(rules.repairs(clean)) == [clean]
    assert not list(rules.repairs(p, checks=0))
    repairs = list(rules.repairs(p))
    assert repairs and all(rules(q) and np.count_nonzero(q.x != p.x) == 1 for q in repairs)
    with pytest.raises(ValueError):
        rules(s.density(seed))

    def evaluate(p):
        assert rules(p)
        return p.x.sum(), np.ones_like(p.x)

    with pytest.raises(ValueError):
        s.polish(p, evaluate, feasible=rules)
    assert s.polish(clean, evaluate, feasible=rules)[0] == clean


def test_mode_selector_and_parity_barrier():
    s = Search(batch=2, steps=1)
    ev = Evaluator(mesh=Mesh(elements=12), objective=ModeTarget())

    def loss(p):
        m = ev(p)
        assert m.ports == (2, 3)
        return m.loss, m.gradient

    history = [(seed, loss(seed)[0])]
    for _, p in s.propose(history):
        best, losses = s.optimize(p, loss)
        assert best == p and losses == (1.0,)
        history.append((p, losses[0]))
    _, broken = s.propose(history)[0]
    value, grad = loss(broken)
    assert 1 - value > 0.05
    h = np.eye(len(grad))[-2] * 1e-6
    diff = (loss(broken.with_x(broken.x + h))[0] - loss(broken.with_x(broken.x - h))[0]) / 2e-6
    np.testing.assert_allclose(diff, grad[-2], atol=2e-7)
    _, trace = s.optimize(broken, loss)
    assert trace[-1] < value
    with pytest.raises(ValueError):
        ModeTarget(source=-1)
    with pytest.raises(ValueError):
        ModeTarget(target=3)(np.eye(5), 2)
