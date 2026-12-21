"""Differentiable reciprocal section providers and invariant modal derivatives."""

from dataclasses import dataclass
from typing import Callable
import numpy as np
from .spectral import modes, cascade


@dataclass(frozen=True)
class OperatorModel:
    """Provide (P,Q) and (dP/dw,dQ/dw) as functions of real width w.

    All sections must use the same transverse basis. Both operators and their
    derivatives must be real symmetric. The eigensolver and matching then use
    exactly the same paths as Strip. A derivative must include the dependence
    of any predicted quantities on the input width.
    """

    evaluate: Callable
    derivative: Callable

    def operators(self, width, *, derivative=False):
        p, q = map(np.asarray, (self.derivative if derivative else self.evaluate)(width))
        if p.shape != q.shape or p.ndim != 2 or p.shape[0] != p.shape[1] or not len(p):
            raise ValueError("Expected equally sized nonempty square operators")
        for matrix in (p, q):
            if (
                not np.isrealobj(matrix)
                or not np.isfinite(matrix).all()
                or not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-11)
            ):
                raise ValueError("Expected finite real symmetric operators")
        return (p + p.T) / 2, (q + q.T) / 2

    def modes(self, width):
        return modes(*self.operators(width))

    def solve(self, widths, lengths):
        widths = np.asarray(widths)
        if widths.ndim != 1 or len(widths) != len(lengths) + 2:
            raise ValueError("Supply one width per section including two leads")
        basis = {w: self.modes(w) for w in np.unique(widths)}
        if len({len(layer.beta) for layer in basis.values()}) != 1:
            raise ValueError("Section basis sizes differ")
        return cascade([basis[w] for w in widths], lengths)


@dataclass(frozen=True)
class ModeDerivative:
    """The columns are (E,H) and the derivative in a parallel-transport gauge.

    reduced is the first-order generator in this basis. Its eigenvalues
    give the first-order beta splittings at an exact degeneracy.
    """

    beta: np.ndarray
    vectors: np.ndarray
    tangent: np.ndarray
    reduced: np.ndarray
    projector: np.ndarray
    dprojector: np.ndarray


def mode_derivative(model, width, indices=(0,), *, gap=1e-7):
    """Differentiate an isolated forward subspace with respect to width.

    The projector includes the complementary backward and evanescent modes.
    Never differentiates ordering or chooses a unique vector at a crossing.
    """
    m = model.modes(width)
    dp, dq = model.operators(width, derivative=True)
    ids = np.asarray(indices)
    if (
        ids.ndim != 1
        or not ids.size
        or ids.dtype.kind not in "iu"
        or len(np.unique(ids)) != ids.size
        or np.any(ids < 0)
        or np.any(ids >= m.count)
    ):
        raise ValueError("Select distinct propagating mode indices")
    if not np.isfinite(gap) or gap <= 0:
        raise ValueError("Need a positive relative gap")
    if dp.shape != m.e.shape or dq.shape != m.e.shape:
        raise ValueError("Mode and derivative dimensions differ")
    vectors = np.block([[m.e, m.e], [m.h, -m.h]])
    eigen = np.r_[m.beta, -m.beta]
    complement = np.delete(np.arange(len(eigen)), ids)
    separation = eigen[ids] - eigen[complement, None]
    if np.any(abs(separation) <= gap * np.maximum(abs(eigen[ids]), abs(eigen[complement, None]))):
        raise ValueError("Selected subspace is not isolated. Include the whole cluster")
    # Left eigenvectors are rows of the inverse, including reactive pairs.
    if np.linalg.cond(vectors) > 1e10:
        raise ValueError("Ill-conditioned modal basis near cutoff or coalescence")
    inv = np.linalg.inv(vectors)
    dgen = np.block([[np.zeros_like(dp), dp], [dq, np.zeros_like(dq)]])
    perturb = inv @ dgen @ vectors
    tangent = vectors[:, complement] @ (perturb[np.ix_(complement, ids)] / separation)
    left_tangent = (perturb[np.ix_(ids, complement)] / separation.T) @ inv[complement]
    right, left = vectors[:, ids], inv[ids]
    return ModeDerivative(
        m.beta[ids],
        right,
        tangent,
        perturb[np.ix_(ids, ids)],
        right @ left,
        tangent @ left + right @ left_tangent,
    )
