"""Composable objectives for exterior guided modes."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ModeTarget:
    """Minimize one minus the selected guided power from left to right.

    Indices are zero-based within each lead in solver order. Check mode
    identity separately before comparing different leads or wavelengths.
    """

    target: int = 1
    source: int = 0

    def __post_init__(self):
        if any(type(i) is not int or i < 0 for i in (self.target, self.source)):
            raise ValueError("Expected nonnegative integer mode indices")

    def __call__(self, s, left):
        if self.source >= left or self.target >= len(s) - left:
            raise ValueError("Target or source outside guided mode set")
        row = left + self.target
        seed = np.zeros_like(s)
        amp = s[row, self.source]
        seed[row, self.source] = -2 * amp.conjugate()
        return 1 - abs(amp) ** 2, seed

    def config(self):
        return dict(name="mode_target", target=self.target, source=self.source)
