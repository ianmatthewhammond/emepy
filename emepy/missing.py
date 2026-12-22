"""Estimate the light that the retained modes cannot carry.

At a junction the modes on the far side cannot reproduce the incoming field
exactly. The remainder is light that would radiate or stay in decaying fields.
Looking at one junction is not enough: cut a steep taper into more slices and
each remainder shrinks while their sum stays the same. The estimate therefore
adds the remainders as fields, each with the phase of light at grazing angle
in the cladding. They add up over a steep section and cancel over a gradual one.
"""

import numpy as np

from .scattering import traces


def groups(modes, tolerance=1e-6):
    """Index lists of modes with equal effective index, whose basis is arbitrary."""
    neff = np.array([np.real(m.neff) for m in modes])
    order, out = np.argsort(neff), []
    for i in order:
        if out and abs(neff[i] - neff[out[-1][-1]]) < tolerance:
            out[-1].append(i)
        else:
            out.append([i])
    return [sorted(g) for g in out]


def _cladding(modes):
    """Highest index on the edge of the window."""
    n = getattr(modes[0], "n", None)
    if n is None:
        return 1.0
    n = np.real(np.atleast_2d(n))
    return float(max(n[0].max(), n[-1].max(), n[:, 0].max(), n[:, -1].max()))


def _remainder(field, basis):
    return field - basis @ np.linalg.lstsq(basis, field, rcond=None)[0]


def _largest(columns, start):
    """Largest relative norm of any combination of the inputs."""
    r = np.linalg.qr(start, mode="r")
    return float(np.linalg.norm(np.linalg.solve(r.conj().T, columns.conj().T), 2))


def missing_light(sections, periods=1, inputs=(None, None)):
    """Power fraction outside the modes, for light entering in each external mode.

    sections are ActivatedLayers. inputs limits how many modes of the first and
    last section count as incident. The answer lists the left modes, then the
    right ones. Modes with equal index share the value of their worst
    combination. Reflections are ignored, so this is an estimate and not a bound.
    """
    sections = list(sections)
    cached = {id(s): traces(s.modes) for s in sections}
    index = max(_cladding(s.modes) for s in (sections[0], sections[-1]))
    k = 2 * np.pi * index / sections[0].wavelength
    found = []
    for chain, count in ((sections * periods, inputs[0]), (sections[::-1] * periods, inputs[1])):
        lead = chain[0].modes[:count]
        fractions = np.zeros(len(lead))
        for group in groups(lead):
            e0, h0 = (t[:, group] for t in cached[id(chain[0])])
            amplitude = np.eye(chain[0].num_modes, dtype=complex)[:, group]
            lost_e, lost_h, phase, worst = 0.0, 0.0, 0.0, 0.0
            for a, b in zip(chain, chain[1:]):
                if a is b:
                    continue
                amplitude = np.exp(1j * a.beta * a.length)[:, None] * amplitude
                phase += k * a.length
                (ea, ha), (eb, hb) = cached[id(a)], cached[id(b)]
                e, h = ea @ amplitude, ha @ amplitude
                turn = np.exp(-1j * phase)
                lost_e = lost_e + turn * _remainder(e, eb)
                lost_h = lost_h + turn * _remainder(h, hb)
                worst = max(worst, _largest(lost_e, e0) * _largest(lost_h, h0))
                amplitude = (hb.conj().T @ e + eb.conj().T @ h) / 2
            fractions[group] = min(worst, 1.0)
        found.append(fractions)
    return np.concatenate(found)
