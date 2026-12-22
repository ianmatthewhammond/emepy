"""Exact gradients of a device with respect to any parameters that shape it."""

from dataclasses import dataclass, replace
import warnings

import numpy as np

from .device import _Frame, _vector_run
from .vector_pixels import project


@dataclass(frozen=True)
class PowerGradient:
    """Power between two ports, and its slope for each parameter."""

    power: float
    slopes: np.ndarray


class Scattering:
    """S-matrix of build(x) and its derivatives, at one fixed resolution.

    build turns a sequence of numbers into a Device. It may change any interior
    section or length. The two leads and the ports must stay the same. The
    window is set by the first design and does not move with the parameters, so
    that results change smoothly. Walls can move out by half of margin. A design
    that breaks the symmetry of the first one needs excitation="all".
    """

    def __init__(self, build, x, *, density=6.5, margin=0.5, excitation="te0", step=1e-5):
        self.build, self.step = build, step
        first = self._device(np.asarray(x, float))
        self.frame = _Frame.around(first, margin)
        self.model = self.frame.model(density, excitation)
        self.leads = (first.sections[0], first.sections[-1], first.ports, first.wavelength)
        self.names = _vector_run(self.frame, self.model).names

    def _device(self, x):
        if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
            raise ValueError("Parameters are a flat sequence of finite numbers")
        return self.build(x)

    def _frame(self, x):
        device = self._device(x)
        if (device.sections[0], device.sections[-1], device.ports, device.wavelength) != self.leads:
            raise ValueError("The parameters must not change the leads, ports or wavelength")
        for (lo, hi), center, size in zip(device._core(), self.frame.shift, self.frame.core):
            if max(abs(lo + center), abs(hi + center)) > (size + self.frame.margin) / 2 + 1e-9:
                raise ValueError("The design outgrew the window of the first one. Start again from here, or pass "
                                 "a larger margin")
        return _Frame(device, self.frame.shift, self.frame.core, self.frame.margin)

    def _solve(self, x, waves=False):
        frame = self._frame(np.asarray(x, float))
        return frame, _vector_run(frame, self.model, waves=waves)

    def s(self, x):
        return self._solve(x)[1].s

    def pullback(self, x, seed):
        """Gradient of real(sum(seed * S)) with one solve, for any number of parameters."""
        x = np.asarray(x, float)
        frame, solved = self._solve(x, waves=True)
        c = solved.to_ports
        layers = len(frame.device.lengths)
        bars = [None] * layers

        decays = [None] * layers

        def keep(j, dp, dq):
            bars[j] = (dp, dq)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            dl = self.model._pullback(frame.sections(), frame.device.lengths, c.T @ np.asarray(seed) @ c, keep,
                                      solved.solution, decays.__setitem__)
        slopes = np.zeros(len(x))
        for i in range(len(x)):
            ends = []
            for sign in (1, -1):
                moved = x.copy()
                moved[i] += sign * self.step
                ends.append(self._frame(moved))
            up, down = ends
            if len(up.device.lengths) != layers or len(down.device.lengths) != layers:
                raise ValueError("The parameters must not change the number of sections")
            slopes[i] = np.dot(dl, np.subtract(up.device.lengths, down.device.lengths)) / (2 * self.step)
            for j, (a, b) in enumerate(zip(up.sections()[1:-1], down.sections()[1:-1])):
                if a != b:
                    dp, dq = (u - v for u, v in zip(self._operators(a), self._operators(b)))
                    slopes[i] -= np.imag(np.sum(bars[j][0] * dp) + np.sum(bars[j][1] * dq)) / (4 * self.step)
                    if decays[j] is not None:
                        slopes[i] += self._false_decay(frame.sections()[j + 1], a, b, decays[j]) / (2 * self.step)
        return slopes

    def _false_decay(self, section, up, down, weights):
        """Change of the decay that a bend's modes lose because the basis is finite."""
        dp, dq = (u - v for u, v in zip(*(self._operators(replace(s, curvature=0.0)) for s in (up, down))))
        raw, e, h = self.model._straight(section)
        n = min(len(raw), len(weights))
        change = np.sum(e[:, :n] * (dq @ e[:, :n]) + h[:, :n] * (dp @ h[:, :n]), axis=0).imag / 2
        return float(np.sum(weights[:n] * change))

    def _operators(self, section):
        # Moving one wall of a symmetric section breaks its symmetry. To first
        # order that does not couple the retained modes, so skip the check.
        return project(self.model, section.pixels(self.model.box, self.model.clad))

    def power_gradient(self, x, out="right@0", source="left@0"):
        try:
            row, column = self.names.index(out), self.names.index(source)
        except ValueError:
            raise ValueError(f"Ports are {self.names}") from None
        t = self.s(x)[row, column]
        seed = np.zeros((len(self.names),) * 2, complex)
        seed[row, column] = 2 * np.conj(t)
        return PowerGradient(float(abs(t) ** 2), self.pullback(x, seed))


def power_gradient(build, x, *, out="right@0", source="left@0", **options):
    """Power of build(x) between two ports and its gradient. Options as in Scattering."""
    return Scattering(build, x, **options).power_gradient(x, out, source)
