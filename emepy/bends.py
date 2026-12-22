"""Devices that follow a curve. Angles are in degrees, lengths in micrometers.

A positive angle turns toward +x. The radius is that of the line through the
middle of the core.
"""

import numpy as np

from .device import Device


def _check(radius, angle, slices=1):
    if not (np.isfinite(radius) and radius > 0 and np.isfinite(angle) and angle):
        raise ValueError("Give a positive radius and an angle that is not zero")
    if type(slices) is not int or slices < 1:
        raise ValueError("slices is a positive integer")


def arc(section, radius, angle=90.0, *, wavelength=1.55):
    """A circular bend between straight leads."""
    _check(radius, angle)
    turn = np.radians(angle)
    return Device([section, section.bent(np.sign(turn) / radius), section], [radius * abs(turn)], wavelength)


def euler(section, radius, angle=90.0, *, p=1.0, slices=20, wavelength=1.55):
    """A bend whose curvature rises and falls evenly, which joins straight guides smoothly.

    radius is the smallest one, in the middle. p is the part of the angle turned
    while the curvature changes, and the rest is a circular arc. slices counts
    the uniform steps of each ramp. Increase it until powers settle.
    """
    _check(radius, angle, slices)
    if not 0 < p <= 1:
        raise ValueError("p is above 0 and at most 1")
    turn = np.radians(angle)
    ramp = radius * p * abs(turn)
    rising = (np.arange(slices) + 0.5) / slices
    curvature = [*rising, *([1.0] if p < 1 else []), *rising[::-1]]
    lengths = [ramp / slices] * slices + ([radius * (1 - p) * abs(turn)] if p < 1 else []) + [ramp / slices] * slices
    bent = [section.bent(np.sign(turn) * c / radius) for c in curvature]
    return Device([section, *bent, section], lengths, wavelength)
