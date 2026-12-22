"""Estimate the light that the retained modes cannot carry.

At a junction the modes on the far side cannot reproduce the incoming field
exactly. The remainder is light that would radiate or stay in decaying fields.
Looking at one junction is not enough: cut a steep taper into more slices and
each remainder shrinks while their sum stays the same. The estimate therefore
adds the remainders as fields, each with the phase of light at grazing angle
in the cladding. They add up over a steep section and cancel over a gradual one.
A second estimate adds them up as plane waves in every direction, because a
grating can radiate at an angle where the first one cancels. The larger counts.
"""

import numpy as np

from .scattering import _weights, traces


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


# Light radiated from places farther apart than about this many wavelengths in
# the cladding is added as power. The result depends on it only weakly.
_ESCAPE = 5.0
# The core draws in more light than a uniform cladding does. This factor brings
# the estimate within a factor of three of full-vector solves of seven strip gratings.
_CORE = 4.0


class _Radiation:
    """Plane waves in a uniform cladding, launched by fields that the modes lack.

    A grating can send light out at any angle. There the lost fields add up in
    phase although they cancel in the grazing direction.
    """

    def __init__(self, modes, k, index, unit, polar=32, azimuth=16):
        first = modes[0]
        x, y = np.asarray(first.x, float), np.asarray(first.y, float)
        q = k * (np.arange(polar) + 0.5) / polar
        angle = 2 * np.pi * np.arange(azimuth) / azimuth
        self.q, angle = (v.ravel() for v in np.meshgrid(q, angle, indexing="ij"))
        kt = np.sqrt(k**2 - self.q**2)
        self.cos, self.sin = np.cos(angle), np.sin(angle)
        root = np.sqrt(np.outer(_weights(x), _weights(y)))
        waves = np.exp(-1j * (kt * self.cos)[:, None] * x), np.exp(-1j * (kt * self.sin)[:, None] * y)
        self.waves, self.root = waves, root
        # Admittance of the two polarizations, in the units of the modes.
        self.admittance = unit * index * np.array([self.q / k, k / self.q])
        area = self.q * (k / polar) * (2 * np.pi / azimuth) / (2 * np.pi) ** 2
        self.weight = np.sqrt(self.admittance * area)

    def _parts(self, columns):
        """Components across and along the transverse wave vector, for each direction and column."""
        half = len(columns) // 2
        first, second = (
            np.einsum("qx,xym,qy->qm", self.waves[0], self.root[..., None] * part.reshape(*self.root.shape, -1),
                      self.waves[1], optimize=True)
            for part in (columns[:half], columns[half:])
        )
        c, s = self.cos[:, None], self.sin[:, None]
        return np.stack([c * second - s * first, c * first + s * second])

    def launch(self, e, h):
        """Amplitudes of forward and backward waves whose squares are powers."""
        e, h = self._parts(e), self._parts(h) / self.admittance[..., None]
        return np.stack([e + h, e - h]) / 2 * self.weight[..., None]

    def turn(self, z):
        phase = np.exp(-1j * self.q * z)
        return np.stack([phase, phase.conj()])[:, None, :, None]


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
    escape = _ESCAPE * 2 * np.pi / k
    first = sections[0].modes
    e, h = (t[:, 0] for t in cached[id(sections[0])])
    unit = np.linalg.norm(h) / np.linalg.norm(e) / np.real(first[0].neff)
    space = _Radiation(first, k, index, unit) if getattr(first[0], "y", None) is not None else None
    lost = {}

    def remainders(a, b):
        # Gratings repeat a few junctions, and lost fields are linear in the
        # amplitudes, so each junction is needed once.
        key = id(a), id(b)
        if key not in lost:
            (ea, ha), (eb, hb) = cached[key[0]], cached[key[1]]
            e, h = _remainder(ea, eb), _remainder(ha, hb)
            onward = (hb.conj().T @ ea + eb.conj().T @ ha) / 2
            lost[key] = e, h, onward, None if space is None else space.launch(e, h)
        return lost[key]

    found = []
    for chain, count in ((sections * periods, inputs[0]), (sections[::-1] * periods, inputs[1])):
        lead = chain[0].modes[:count]
        fractions = np.zeros(len(lead))
        for group in groups(lead):
            e0, h0 = (t[:, group] for t in cached[id(chain[0])])
            amplitude = np.eye(chain[0].num_modes, dtype=complex)[:, group]
            grazing_e, grazing_h, worst = 0.0, 0.0, 0.0
            waves, radiated, z, last = 0.0, np.zeros((len(group),) * 2, complex), 0.0, 0.0
            for a, b in zip(chain, chain[1:]):
                z += a.length
                amplitude = np.exp(1j * a.beta * a.length)[:, None] * amplitude
                if a is b:
                    continue
                e, h, onward, launched = remainders(a, b)
                turn = np.exp(-1j * k * z)
                grazing_e = grazing_e + turn * (e @ amplitude)
                grazing_h = grazing_h + turn * (h @ amplitude)
                worst = max(worst, _largest(grazing_e, e0) * _largest(grazing_h, h0))
                if launched is not None:
                    kept = np.exp(-(z - last) / escape)
                    radiated += (1 - kept) * _gram(waves)
                    waves, last = np.sqrt(kept) * waves + (launched @ amplitude) * space.turn(z), z
                amplitude = onward @ amplitude
            power = np.linalg.eigvalsh(radiated + _gram(waves))[-1]
            fractions[group] = min(max(worst, 1 - np.exp(-_CORE * power)), 1.0)
        found.append(fractions)
    return np.concatenate(found)


def _gram(waves):
    if np.isscalar(waves):
        return 0.0
    flat = waves.reshape(-1, waves.shape[-1])
    return flat.conj().T @ flat
