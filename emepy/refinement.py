"""Adaptive selection of the complete transverse order of a Vector calculation."""

from dataclasses import dataclass, replace
import numpy as np


@dataclass(frozen=True)
class Sample:
    order: tuple
    stretch: float
    transmission: float
    reflection: float
    gain: float
    width_slope: float | None
    dimensions: int
    ports: tuple


@dataclass(frozen=True)
class Refinement:
    history: tuple
    converged: bool
    reason: str
    order: tuple


def refine(
    model,
    widths,
    lengths,
    orders,
    *,
    power_tol=1e-3,
    reflection_tol=1e-4,
    slope_tol=0.01,
    variable=None,
    stretch_check=0.7,
    consecutive=2,
):
    """Refine harmonics until fundamental powers and an optional slope stabilize.

    Increase both transverse orders monotonically. A candidate needs repeated
    agreements, stable guided port counts, no significant gain and an extra
    calculation at another absorption strength. This is a local stopping test.
    Varying the physical domain independently is still important.
    """
    from .vector import Vector

    if not isinstance(model, Vector) or (
        model.stretch <= 0
        or stretch_check <= 0
        or stretch_check == 1
        or not np.isfinite(stretch_check)
    ):
        raise ValueError(
            "Require a stretched Vector solver and a different positive stretch factor"
        )
    tolerances = np.asarray([power_tol, reflection_tol, slope_tol])
    if (
        not np.isfinite(tolerances).all()
        or np.any(tolerances < 0)
        or type(consecutive) is not int
        or consecutive < 1
    ):
        raise ValueError("Need nonnegative tolerances and positive consecutive count")
    orders = [tuple(order) for order in orders]
    if (
        not orders
        or any(len(o) != 2 for o in orders)
        or any(b == a or any(x < y for x, y in zip(b, a)) for a, b in zip(orders, orders[1:]))
    ):
        raise ValueError("Supply increasing pairs of harmonic orders")
    if variable is not None and (
        type(variable) is not int
        or not 0 <= variable < len(lengths)
        or not np.isscalar(widths[variable + 1])
    ):
        raise ValueError("Expected a numeric strip and its zero-based interior index")
    log = []

    def measure(m):
        sol = m.solve(widths, lengths)
        slope = None
        ports = (sol.layers[0].count, sol.layers[-1].count)
        if variable is not None:
            seed = np.zeros_like(sol.s)
            seed[ports[0], 0] = 2 * np.conj(sol.s[ports[0], 0])
            slope = float(m.geometry_vjp(widths, lengths, seed, [(variable, 0, "width")])[0][0])
        row = Sample(
            m.order,
            m.stretch,
            sol.transmission,
            sol.reflection,
            float(np.linalg.norm(sol.s, 2) ** 2),
            slope,
            len(sol.layers[0].beta),
            ports,
        )
        log.append(row)
        return row

    def ok(a, b):
        return (
            a.ports == b.ports
            and max(a.gain, b.gain) <= 1.001
            and abs(a.transmission - b.transmission) <= power_tol
            and abs(a.reflection - b.reflection) <= reflection_tol
            and (variable is None or abs(a.width_slope - b.width_slope) <= slope_tol)
        )

    previous = None
    streak = 0
    reason = "Insufficient successive agreements"
    for order in orders:
        main = replace(model, order=order)
        a = measure(main)
        streak = streak + 1 if previous is not None and ok(a, previous) else 0
        previous = a
        if streak >= consecutive:
            b = measure(replace(main, stretch=main.stretch * stretch_check))
            if ok(a, b):
                return Refinement(tuple(log), True, "Order and stretch checks passed", order)
            reason = "Secondary stretch check failed"
            streak = 0
    return Refinement(tuple(log), False, reason, orders[-1])
