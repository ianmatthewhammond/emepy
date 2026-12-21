from dataclasses import asdict
import json

import numpy as np
import pytest
from emepy import Mask, Mesh
from emepy.robust import constraints, evaluate, optimize, snap_nm, summarize, TRAIN, GRID

pytestmark = pytest.mark.fast
base = Mask([[-0.3, -0.1, 0, 0.1], [-0.4, -0.1, 0, 0.1], [-0.3, 0.1], [-0.3, 0]], [0.15] * 4)


def test_immutable_mask_bias():
    assert Mask(**json.loads(json.dumps(asdict(base)))) == base == base.unpack(base.pack())
    positive = base.shifted(20)
    np.testing.assert_allclose(positive.rows[0], [-0.31, -0.09, -0.01, 0.11])
    assert positive.lengths == base.lengths
    assert len(TRAIN) == 9 and len(set(GRID) - set(TRAIN)) == 16
    assert constraints(base)[0].shape[1] == 16


def test_constraints_reject():
    for rows in (
        [[0.24, 0.36]],
        [[0.1, 0.2], [-0.2, -0.09]],
        [[0.13, 0.25]],
        [[0.1, 0.19]],
        [[0.1, 0.41]],
    ):
        with pytest.raises(ValueError):
            constraints(Mask(rows, [0.6 / len(rows)] * len(rows)))
    with pytest.raises(ValueError):
        Mask([[0.2, 0.15]], [0.6])
    with pytest.raises(ValueError):
        constraints(Mask([[-0.1, 0.1]], [0.5]))


def test_rounding_preserves_600nm_and_margins():
    d = Mask(base.rows, [0.1497, 0.1496, 0.1505, 0.1502])
    snapped = snap_nm(d)
    np.testing.assert_allclose(snapped.lengths, [0.15, 0.15, 0.15, 0.15])
    assert snap_nm(snapped) == snapped


def test_bias_applied_to_leads_and_intervals():
    from emepy import IntervalTE, Experiment

    mesh = Mesh(10)
    actual = evaluate(base, mesh, [(1500, -20)])[0]
    model = IntervalTE(Experiment(wavelength=1.5, left=0.28, right=0.56), mesh)
    shifted = base.shifted(-20)
    ref = model.evaluate(shifted.rows, shifted.lengths)
    assert actual["T"] == pytest.approx(ref["T"], abs=1e-11)
    np.testing.assert_allclose(actual["gradient"], ref["gradient"], atol=2e-9)


def test_capped_epigraph_and_scenarios():
    cases = ((1500, 20), (1600, -20))
    r = optimize(base, mesh=Mesh(10), cases=cases, steps=3)
    t = r["history"][r["index"]]
    assert t["worst"] >= r["history"][0]["worst"]
    assert t["worst"] == summarize(t["samples"], cases)["worst"]
    constraints(Mask(**r["mask"]))
    with pytest.raises(ValueError):
        summarize(t["samples"], TRAIN)
    with pytest.raises(ValueError):
        summarize(t["samples"] * 2, cases)
    with pytest.raises(ArithmeticError):
        summarize([dict(t["samples"][0], gain=1.01)], cases[:1])


def test_no_duplicate_objectives_or_callback_contamination():
    with pytest.raises(ValueError, match="Repeated"):
        optimize(base, cases=TRAIN * 2)

    def observe(r):
        r["feasible"] = False
        r["samples"][0]["T"] = 3.0

    outcome = optimize(base, cases=TRAIN[:1], mesh=Mesh(10), steps=1, observe=observe)
    record = outcome["history"][outcome["index"]]
    assert record["feasible"] and record["samples"][0]["T"] <= 1.0


def test_specialized_waves_equal_full_match():
    from emepy import IntervalTE
    from emepy.spectral import cascade

    sol = IntervalTE(mesh=Mesh(10)).solve(base.rows, base.lengths)
    other = cascade(sol.layers, sol.lengths)
    np.testing.assert_allclose(sol.s, other.s, atol=1e-10, rtol=1e-10)
    for a, b in zip(sol.waves, other.waves, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10)
