"""Thin slices without all modes, against the cascade of complete modes."""

from dataclasses import replace

import numpy as np
import pytest

from emepy import Block, CrossSection, Device, Vector
from emepy.device import _Frame, _other_beats, _vector_run
from emepy.march import March
from emepy.periodic import scatter

pytestmark = pytest.mark.fast
SHARED = dict(stretch=4., core=1.444, clad=1.444)


def guides(*centers, width=.5):
    return CrossSection([Block((x - width / 2, x + width / 2), (-.11, .11), 3.4757) for x in centers], 1.444)


def cascade(models, sections, lengths):
    known = {key: key[0].modes(key[1]) for key in {*zip(models, sections)}}
    return scatter([known[key] for key in zip(models, sections)], lengths)


@pytest.mark.parametrize("kind", ["taper", "two guides", "lopsided", "long middle"])
def test_same_matrix_as_complete_modes(kind):
    pair = Vector((14, 6), (2.4, 1.2), symmetry=(False, True), **SHARED)
    if kind == "taper":
        sections = [guides(0., width=w) for w in (.5, .55, .65, .75, .85, .95, 1.)]
        models = [Vector((9, 8), (2., 1.2), **SHARED)] * 7
    else:
        offsets = (.7, .65, .6, .55, .5, .45, .4)
        sections = [guides(-d, d) for d in offsets]
        models = [replace(pair, walls=((-d - .25, -d + .25, d - .25, d + .25), (-.11, .11))) for d in offsets]
        if kind == "lopsided":
            sections[2] = guides(-.3, .6)
    lengths = [.25, .25, .7, .25, 10. if kind == "long middle" else .25]
    full, march = cascade(models, sections, lengths), March(models, sections, lengths)
    assert len(march.parts) == (2 if kind in ("two guides", "long middle") else 1)
    np.testing.assert_allclose(march.solve().s, full.s, atol=1e-9)
    for a, b in zip(march.layers, full.layers):
        assert a.count == b.count
        np.testing.assert_allclose(a.beta[: a.count], b.beta[: b.count], atol=1e-7)
    # Forgotten slices are made again.
    march.forget()
    np.testing.assert_allclose(march.solve().s, full.s, atol=1e-9)


def test_convergence_checks_agree():
    offsets = (.7, .65, .6, .55, .5, .45)
    device = Device([guides(-d, d) for d in (*offsets, *offsets[::-1])], [.25] * 10)
    frame = _Frame.around(device, .5)
    results = []
    for march in (True, False):
        old, new = (_vector_run(frame, frame.model(d, "te0"), follow=march) for d in (4, 5))
        assert hasattr(new.solution, "march") == march
        results.append(_other_beats(new.solution, old.solution) if march else None)
    models = frame.follow(frame.model(5, "te0"))
    coarse = frame.follow(frame.model(4, "te0"))
    new, old = (cascade(m, frame.sections(), device.lengths) for m in (models, coarse))
    for a, b in zip(results[0], _other_beats(new, old)):
        np.testing.assert_allclose(a, b, atol=1e-7)
