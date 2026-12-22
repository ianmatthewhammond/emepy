"""One description of a device, solved to a requested accuracy."""

from dataclasses import dataclass, field
from time import perf_counter
import warnings

import numpy as np

from .sections import CrossSection


@dataclass
class Result:
    """Scattering matrix with an estimate of how far to trust it.

    s[out, in] uses the ports in order. Mode amplitudes are power normalized,
    so power(out, in) is a fraction of the incident power.

    uncertainty is the largest change of any such power in the last refinements
    for the vector method. For the fd_modes method it is an estimate of the power
    outside the retained modes, which no refinement has confirmed. converged is
    therefore only ever true for the vector method. leads holds the first and
    last cross-section. symmetry says on which axes only even modes were kept.
    """

    s: np.ndarray
    ports: tuple
    wavelength: float
    method: str
    uncertainty: float
    tolerance: float
    neff: np.ndarray
    history: list = field(default_factory=list)
    leads: tuple = ()
    symmetry: tuple = (False, False)

    @property
    def within_tolerance(self):
        return bool(self.uncertainty <= self.tolerance)

    @property
    def converged(self):
        return self.method == "vector" and self.within_tolerance

    def power(self, out="right@0", source="left@0"):
        return float(abs(self.s[self.ports.index(out), self.ports.index(source)]) ** 2)

    def data(self):
        """Plain values for JSON. Complex numbers become [real, imaginary]."""
        return dict(
            ports=list(self.ports),
            s=np.stack([self.s.real, self.s.imag], axis=-1).tolist(),
            wavelength=self.wavelength,
            method=self.method,
            uncertainty=self.uncertainty,
            tolerance=self.tolerance,
            converged=self.converged,
            neff=self.neff.tolist(),
            history=self.history,
        )


@dataclass(frozen=True)
class Device:
    """Cross-sections along z. The first and last are leads without a length."""

    sections: tuple
    lengths: tuple
    wavelength: float = 1.55

    def __post_init__(self):
        sections = tuple(s if isinstance(s, CrossSection) else CrossSection(**s) for s in self.sections)
        lengths = tuple(float(v) for v in self.lengths)
        if len(sections) < 2 or len(lengths) != len(sections) - 2:
            raise ValueError("Give two leads, and one length for each section between them")
        if any(not np.isfinite(v) or v < 0 for v in lengths) or not 0 < self.wavelength < np.inf:
            raise ValueError("Lengths and wavelength must be finite and positive")
        if len({s.background for s in sections}) != 1:
            raise ValueError("All sections need the same background index")
        object.__setattr__(self, "sections", sections)
        object.__setattr__(self, "lengths", lengths)

    def data(self):
        return dict(
            sections=[s.data() for s in self.sections],
            lengths=list(self.lengths),
            wavelength=self.wavelength,
        )

    def _core(self):
        """Limits of everything that can guide light, and the smallest feature."""
        spans = ([], [])
        for section in self.sections:
            for b in section.blocks:
                if b.index > section.background:
                    for out, span in zip(spans, (b.x, b.y)):
                        out.extend(v for v in span if v is not None)
        if not all(spans):
            raise ValueError("No section has a core above the background index")
        return [(min(v), max(v)) for v in spans]

    def _centered(self):
        """Move the core to the origin so that symmetric devices are recognized."""
        (x0, x1), (y0, y1) = self._core()
        moved = [s.shifted(-(x0 + x1) / 2, -(y0 + y1) / 2) for s in self.sections]
        return moved, (x1 - x0, y1 - y0)

    def solve(self, method="vector", *, tolerance=0.005, **options):
        """Solve for the scattering matrix between the two leads.

        "vector" matches complete full-vector fields and refines itself until
        the port powers settle. "fd_modes" uses a few finite difference modes. It
        is faster on wide sections, and approximates light those modes miss.
        """
        solvers = {"vector": _solve_vector, "fd_modes": _solve_modes}
        if method not in solvers:
            raise ValueError(f"Choose a method from {sorted(solvers)}")
        if not 0 < tolerance < 1:
            raise ValueError("tolerance is a fraction of the incident power")
        result = solvers[method](self, tolerance, **options)
        result.leads = (self.sections[0], self.sections[-1])
        if not result.within_tolerance:
            warnings.warn(
                f"Port powers are uncertain by about {result.uncertainty:.2g}, above the tolerance of "
                f"{tolerance:.2g}. See Result.history.",
                RuntimeWarning, stacklevel=2,
            )
        return result


def _ports(left, right):
    return tuple([f"left@{i}" for i in range(left)] + [f"right@{i}" for i in range(right)])


def _even(section, box):
    p = section.pixels(box)
    return tuple(
        bool(np.allclose(e, -e[::-1], atol=1e-9) and np.allclose(m, m[::-1]))
        for e, m in ((p.x_edges, p.epsilon), (p.y_edges, p.epsilon.T))
    )


def _change(a, b):
    """Largest difference in port powers. Ports are compared in order of index."""
    if a.shape != b.shape:
        return 1.0
    return float(np.max(abs(abs(a) ** 2 - abs(b) ** 2)))


def _solve_vector(device, tolerance, *, excitation="all", margin=0.5, densities=(3, 4, 5, 6.5, 8, 10),
                  max_size=1500):
    """Raise harmonics per micrometer until powers settle, then widen the window.

    excitation="te0" keeps only modes that the fundamental quasi-TE mode can
    couple to, using each axis on which the whole device is symmetric. It gives
    the same TE0 powers in less time, and the remaining ports are renumbered.
    max_size bounds the number of basis functions and so the run time.
    """
    from .vector import Vector

    if excitation not in ("all", "te0"):
        raise ValueError('excitation is "all" or "te0"')
    sections, core = device._centered()
    background = sections[0].background
    history = []

    def run(density, margin):
        box = tuple(size + 2 * margin for size in core)
        even = (False, False)
        if excitation == "te0":
            even = tuple(map(all, zip(*(_even(s, box) for s in sections))))
        padding = 0.5
        top = [int(np.ceil(density * (b + 2 * padding))) for b in box]
        order = tuple(max(3, (n + 1) // 2 if e else n) for n, e in zip(top, even))
        nx, ny = (n if e else n + 1 for n, e in zip(order, even))
        size = 2 * nx * ny
        if size > max_size:
            return None
        start = perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            model = Vector(order=order, box=box, padding=padding, symmetry=even, height=core[1],
                           wavelength=device.wavelength, core=background, clad=background)
            solution = model.solve(sections, device.lengths)
        history.append(dict(
            density=density, margin=margin, size=size, seconds=round(perf_counter() - start, 3),
        ))
        return solution

    def ports(solution):
        return solution.layers[0].count, solution.layers[-1].count

    uncertainty, previous, best = 1.0, None, None
    for density in densities:
        try:
            solution = run(density, margin)
        except ValueError as error:
            # Coarse bases can lack a clean guided mode. Finer ones recover.
            history.append(dict(density=density, margin=margin, error=str(error)))
            previous = None
            continue
        if solution is None:
            history.append(dict(density=density, margin=margin, error="max_size reached"))
            break
        best = solution
        if previous is not None:
            uncertainty = history[-1]["change"] = _change(solution.s, previous.s)
            if uncertainty <= tolerance:
                wide = run(density, 1.5 * margin)
                if wide is None:
                    history.append(dict(density=density, margin=1.5 * margin, error="max_size reached"))
                    uncertainty = max(uncertainty, 2 * tolerance)
                    break
                moved = history[-1]["change"] = _change(wide.s, solution.s)
                best, uncertainty = wide, max(uncertainty, moved)
                if moved <= tolerance:
                    break
                margin *= 1.5
                solution = wide
        previous = solution
    if best is None:
        raise ValueError(f"No usable solution. Last problem: {history[-1].get('error')}")
    k = 2 * np.pi / device.wavelength
    leads = [layer.beta[: layer.count].real / k for layer in (best.layers[0], best.layers[-1])]
    return Result(best.s, _ports(*ports(best)), device.wavelength, "vector", uncertainty, tolerance,
                  np.concatenate(leads), history, symmetry=best.layers[0].model.symmetry)


def _solve_modes(device, tolerance, *, num_modes=1, spacing=0.03, margin=0.8, closure="dual", mode_buffer=0):
    """Finite difference modes joined by EME. spacing is the grid step."""
    from .eme import EME
    from .fd import MSEMpy
    from .models import Layer
    from .tools import get_epsfunc

    sections, core = device._centered()
    start = perf_counter()
    axes = []
    for size in core:
        half = size / 2 + margin
        axes.append(np.linspace(-half, half, 2 * int(np.ceil(half / spacing)) + 1))
    x, y = axes
    cells = [(a[1:] + a[:-1]) / 2 for a in axes]
    solvers = {}
    for section in set(sections):
        index = section.average_index(x, y)
        epsfunc = get_epsfunc(None, None, None, None, None, None, profile=index, nx=cells[0], ny=cells[1])
        solvers[section] = MSEMpy(wl=device.wavelength, x=x, y=y, epsfunc=epsfunc, num_modes=num_modes,
                                  core_index=float(index.max()), cladding_index=section.background)
    layers = [
        Layer(solvers[s], num_modes, device.wavelength, length)
        for s, length in zip(sections, (0.0, *device.lengths, 0.0))
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        eme = EME(layers, quiet=True, method=closure, mode_buffer=mode_buffer, cache_size=len(layers))
        s = eme.s_parameters()[0]
    counts = eme.network.left_ports, eme.network.right_ports
    ends = eme.activated_layers[0][0], eme.activated_layers[0][-1]
    neff = [np.real([m.neff for m in end.modes[:n]]) for end, n in zip(ends, counts)]
    gap = float(np.max(eme.missing_light))
    note = dict(num_modes=num_modes, grid=[len(x), len(y)], seconds=round(perf_counter() - start, 3),
                missing_light=gap)
    return Result(s, _ports(*counts), device.wavelength, "fd_modes", gap, tolerance, np.concatenate(neff), [note])
