"""One description of a device, solved to a requested accuracy."""

from dataclasses import dataclass, field, replace
from time import perf_counter
from types import SimpleNamespace
import warnings

import numpy as np

from .march import March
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
class Port:
    """One waveguide of a lead that has several, drawn without its neighbors.

    Results then refer to modes 0 to modes-1 of that waveguide alone.
    """

    name: str
    side: str
    section: CrossSection
    modes: int = 1

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name or "@" in self.name or "," in self.name:
            raise ValueError("Port names cannot be empty or contain @ or a comma")
        if self.side not in ("left", "right") or type(self.modes) is not int or self.modes < 1:
            raise ValueError("A port has a side, left or right, and at least one mode")
        if not isinstance(self.section, CrossSection):
            object.__setattr__(self, "section", CrossSection(**self.section))

    def data(self):
        return dict(name=self.name, side=self.side, section=self.section.data(), modes=self.modes)


@dataclass(frozen=True)
class Device:
    """Cross-sections along z. The first and last are leads without a length.

    Without ports, results use the modes of each whole lead, named left@0 and
    so on. With ports, they use the modes of separate waveguides.
    """

    sections: tuple
    lengths: tuple
    wavelength: float = 1.55
    ports: tuple = ()

    def __post_init__(self):
        sections = tuple(s if isinstance(s, CrossSection) else CrossSection(**s) for s in self.sections)
        lengths = tuple(float(v) for v in self.lengths)
        if len(sections) < 2 or len(lengths) != len(sections) - 2:
            raise ValueError("Give two leads, and one length for each section between them")
        if any(not np.isfinite(v) or v < 0 for v in lengths) or not 0 < self.wavelength < np.inf:
            raise ValueError("Lengths and wavelength must be finite and positive")
        ports = tuple(p if isinstance(p, Port) else Port(**p) for p in self.ports)
        if ports and ({p.side for p in ports} != {"left", "right"} or len({p.name for p in ports}) != len(ports)):
            raise ValueError("Give uniquely named ports on both sides, or none")
        ports = tuple(sorted(ports, key=lambda p: p.side))
        if any(s.curvature for s in (sections[0], sections[-1], *(p.section for p in ports))):
            raise ValueError("Leads and ports must be straight. Put bent sections between them")
        if len({s.background for s in (*sections, *(p.section for p in ports))}) != 1:
            raise ValueError("All sections need the same background index")
        object.__setattr__(self, "sections", sections)
        object.__setattr__(self, "lengths", lengths)
        object.__setattr__(self, "ports", ports)

    def data(self):
        return dict(
            sections=[s.data() for s in self.sections],
            lengths=list(self.lengths),
            wavelength=self.wavelength,
            ports=[p.data() for p in self.ports],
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
        dx, dy = -(x0 + x1) / 2, -(y0 + y1) / 2
        moved = [s.shifted(dx, dy) for s in self.sections]
        ports = [replace(p, section=p.section.shifted(dx, dy)) for p in self.ports]
        return moved, ports, (x1 - x0, y1 - y0)

    def solve(self, method="vector", *, tolerance=0.005, port_modes=None, **options):
        """Solve for the scattering matrix between the two leads.

        "vector" matches complete full-vector fields and refines itself until
        the port powers settle. "fd_modes" uses a few finite difference modes. It
        is faster on wide sections, and approximates light those modes miss.

        port_modes reports only the lowest modes of each lead, and judges
        convergence by them. A higher mode close to cutoff can otherwise hold up
        a result it has nothing to do with, above all in bends.
        """
        if port_modes is not None:
            if self.ports:
                raise ValueError("The ports of this device already say how many modes to report")
            ports = [Port(side, side, self.sections[i], port_modes) for side, i in (("left", 0), ("right", -1))]
            self = replace(self, ports=ports)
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
                f"{tolerance:.2g}. {_reason(result.history)}See Result.history.",
                RuntimeWarning, stacklevel=2,
            )
        return result


def _names(left, right):
    return tuple([f"left@{i}" for i in range(left)] + [f"right@{i}" for i in range(right)])


def _port_matrix(ports, leads, overlap):
    """Express modes of single waveguides in the modes of the whole leads.

    leads holds the number of modes on each side. overlap(side, port) returns
    the amplitude of each lead mode in each mode of the waveguide. The third
    result is the largest power fraction of a waveguide mode that the lead
    modes miss, which grows when neighboring waveguides couple at the lead.
    """
    rows, names, missing = [], [], 0.0
    offset = dict(left=0, right=leads[0])
    for port in ports:
        c = overlap(port.side, port)
        if len(c) < port.modes:
            raise ValueError(f"Port {port.name} guides {len(c)} modes, fewer than the {port.modes} requested")
        row = np.zeros((port.modes, sum(leads)), complex)
        row[:, offset[port.side] : offset[port.side] + c.shape[1]] = c[: port.modes]
        rows.append(row)
        missing = max(missing, float(np.max(abs(1 - np.sum(abs(row) ** 2, axis=1)))))
        names += [f"{port.name}@{k}" for k in range(port.modes)]
    return np.vstack(rows), tuple(names), missing


def _reason(history):
    error = history[-1].get("error") if history else None
    return f"The last refinement failed: {error}. " if error else ""


def _even(section, box):
    p = section.pixels(box)
    return tuple(
        not (section.curvature and axis == "x") and bool(np.allclose(e, -e[::-1], atol=1e-9) and np.allclose(m, m[::-1]))
        for axis, e, m in (("x", p.x_edges, p.epsilon), ("y", p.y_edges, p.epsilon.T))
    )


def _change(a, b):
    """Largest difference in port powers. Ports are compared in order of index."""
    if a.shape != b.shape:
        return 1.0
    return float(np.max(abs(abs(a) ** 2 - abs(b) ** 2)))


@dataclass(frozen=True)
class _Frame:
    """A device in solver coordinates, with a window that can be kept fixed."""

    device: Device
    shift: tuple
    core: tuple
    margin: float

    @classmethod
    def around(cls, device, margin):
        (x0, x1), (y0, y1) = device._core()
        return cls(device, (-(x0 + x1) / 2, -(y0 + y1) / 2), (x1 - x0, y1 - y0), margin)

    @property
    def box(self):
        return tuple(size + 2 * self.margin for size in self.core)

    def sections(self):
        return [s.shifted(*self.shift) for s in self.device.sections]

    def ports(self):
        return [replace(p, section=p.section.shifted(*self.shift)) for p in self.device.ports]

    def model(self, density, excitation):
        from .vector import Vector

        sections, box = self.sections(), self.box
        padding, stretch = self._absorber(box)
        even = (False, False)
        if excitation == "te0":
            drawn = {*sections, *(p.section for p in self.ports())}
            even = tuple(map(all, zip(*(_even(s, box) for s in drawn))))
        top = [int(np.ceil(density * (b + 2 * pad))) for b, pad in zip(box, padding)]
        order = tuple(max(3, (n + 1) // 2 if e else n) for n, e in zip(top, even))
        background = sections[0].background
        return Vector(order=order, box=box, padding=padding, stretch=stretch, symmetry=even, height=self.core[1],
                      wavelength=self.device.wavelength, core=background, clad=background,
                      walls=self._walls(box))

    def _walls(self, box):
        """Places on both axes where the sections have walls, one for each group closer than the basis can tell.

        The basis can only gather in a few places. If the walls are nearly
        everywhere, as in a coupler with S-bends, those of the leads stay and
        those that much of the length has. Phases build up there.
        """
        sections = self.sections()
        most = max(self.device.lengths, default=0.0) or 1.0
        weights = [most, *self.device.lengths, most]
        out = []
        for name, size, core in zip("xy", box, self.core):
            groups, mirrored = _groups(sections, weights, name, size, {0, len(sections) - 1})
            if _crowded(groups, mirrored, core):
                total = [sum(w for _, w, _ in g) for g in groups]
                groups = [g for g, w in zip(groups, total) if w >= 0.2 * max(total) or any(end for *_, end in g)]
            out.append(_middles(groups, mirrored))
        return tuple(out)

    def follow(self, model):
        """A model for each section with walls where that section and its neighbors have them.

        One model serves all sections if its walls already fit them.
        """
        sections, walls = self.sections(), []
        for name, size, core, shared in zip("xy", model.box, self.core, model.walls):
            groups, mirrored = _groups(sections, [1.0] * len(sections), name, size)
            if not _crowded(groups, mirrored, core):
                walls.append([shared] * len(sections))
                continue
            near = [range(max(0, i - 1), min(len(sections), i + 2)) for i in range(len(sections))]
            walls.append([_middles(*_groups([sections[j] for j in js], [1.0 if j == i else 1e-3 for j in js], name, size))
                          for i, js in enumerate(near)])
        models = {pair: replace(model, walls=pair) for pair in {*zip(*walls)}}
        return [models[pair] for pair in zip(*walls)]

    def _absorber(self, box):
        """Thickness per axis and strength.

        A weaker one reflects light that a grating or a step radiates. Bends
        send more of it sideways, so they get a thicker one if there is room.
        """
        bent = [s for s in self.sections() if s.curvature]
        # The window has to end before the center of the tightest bend.
        room = min((0.94 / abs(s.curvature) - abs(s.axis) - box[0] / 2 for s in bent), default=0.0)
        return ((1.0, 0.5), 3.0) if room >= 1.0 else ((0.5, 0.5), 4.0)


def _groups(sections, weights, name, size, ends=()):
    """Walls on one axis as groups of (place, weight, belongs to an end), and whether they are symmetric."""
    from .vector import WALL_REACH

    weight, marked = {}, set()
    for i, (section, length) in enumerate(zip(sections, weights)):
        walls = {round(v, 6) for b in section.blocks for v in getattr(b, name)
                 if v is not None and abs(v) < size / 2 - 1e-6}
        marked |= walls if i in ends else set()
        for v in walls:
            weight[v] = weight.get(v, 0.0) + length + 1e-6
    found = np.array(sorted(weight))
    # Keep the symmetry of the device, even if the solver does not use it. A drawing
    # grid can shift it by a nanometer or two.
    mirrored = bool(len(found)) and max(np.min(abs(found + v)) for v in found) < 2e-3
    groups = []
    for v in sorted(found, key=abs) if mirrored else found:
        place = abs(v) if mirrored else v
        if groups and place - groups[-1][0][0] <= 2 * WALL_REACH:
            groups[-1].append((place, weight[v], v in marked))
        else:
            groups.append([(place, weight[v], v in marked)])
    return groups, mirrored


def _crowded(groups, mirrored, core):
    from .vector import WALL_REACH

    return 2 * WALL_REACH * len(groups) * (1 + mirrored) > core / 2


def _middles(groups, mirrored):
    middle = {round(float(sum(v * w for v, w, _ in g) / sum(w for _, w, _ in g)), 9) for g in groups}
    return tuple(sorted(middle | {-v for v in middle} if mirrored else middle))


def _smooth(sections, lengths):
    """Whether many different straight sections follow each other, as in tapers and S-bends."""
    inner = [s for s, length in zip(sections[1:-1], lengths) if length]
    return len({*inner}) > max(3, 0.4 * len(inner)) and not any(s.curvature for s in inner)


def _solve_each(models, sections, lengths):
    """Like Vector.solve, with a basis for each section."""
    from .periodic import scatter

    known = {}
    for pair in zip(models, sections):
        if pair not in known:
            known[pair] = pair[0].modes(pair[1])
            pair[0].__dict__.pop("_geometry", None)  # several full matrices for each model
    layers = [known[pair] for pair in zip(models, sections)]
    if not layers[0].count or not layers[-1].count:
        raise ValueError("Missing guided lead. Refine the basis or expand the domain")
    solution = scatter(layers, lengths)
    models[0]._check(solution.s, layers[0], layers[-1])
    return solution


def _vector_run(frame, model, *, waves=False, follow=False):
    """Solve at one resolution. to_ports maps lead modes to the reported ports.

    follow=True lets the walls of the basis move with those of the sections.
    """
    sections, ports = frame.sections(), frame.ports()
    models = frame.follow(model) if follow else [model] * len(sections)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if follow and _smooth(sections, frame.device.lengths):
            solution = March(models, sections, frame.device.lengths).checked()
        elif all(m is models[0] for m in models):
            model = models[0]
            solution = model.solve(sections, frame.device.lengths, waves=waves)
        else:
            solution = _solve_each(models, sections, frame.device.lengths)
        ends = dict(left=solution.layers[0], right=solution.layers[-1])
        # A lead with a single waveguide is its own port.
        known = {sections[0]: solution.layers[0], sections[-1]: solution.layers[-1]}
        solved = {p.section: known.get(p.section) or ends[p.side].model.modes(p.section) for p in ports}
    counts = [end.count for end in ends.values()]
    k = 2 * np.pi / model.wavelength

    def overlap(side, port):
        alone, end = solved[port.section], ends[side]
        return alone.e[:, : alone.count].T @ end.h[:, : end.count]

    if ports:
        c, names, missing = _port_matrix(ports, counts, overlap)
        neff = [solved[p.section].beta[: p.modes].real / k for p in ports]
    else:
        c, names, missing = np.eye(sum(counts)), _names(*counts), 0.0
        neff = [end.beta[: end.count].real / k for end in ends.values()]
    return SimpleNamespace(s=c @ solution.s @ c.T, names=names, neff=np.concatenate(neff), missing=missing,
                           to_ports=c, solution=solution, symmetry=model.symmetry)


def _fringes(new, old):
    """How much power reflections could move between ports, given the index error.

    Reflections interfere with the phase between them, and the phase follows
    from the effective indices. Powers can agree between two coarse runs that
    both put a stop band or a fringe in the wrong place. This adds up the small
    reflections of each guided mode for every index shift up to the change
    between the runs, and returns the largest difference in reflected power.
    """
    layers, lengths = new.layers, np.r_[0.0, new.lengths]
    joined = [(a, b if a.model == b.model else a.model.express(b)) for a, b in zip(layers, layers[1:])]
    total = np.sum(lengths)
    worst = 0.0
    if not total:
        return worst
    for m in range(min(min(b.count for b in layers), min(b.count for b in old.layers))):
        beta = np.array([b.beta[m].real for b in layers[:-1]])
        shift = np.max(abs(beta - [b.beta[m].real for b in old.layers[:-1]]))
        steps = [(a.e[:, m] @ b.h[:, m] - b.e[:, m] @ a.h[:, m]) / 2 if a is not b else 0.0 for a, b in joined]
        at = np.cumsum(lengths)
        shifts = np.linspace(-shift, shift, 2 * int(np.ceil(8 * shift * total / np.pi)) + 1)
        phase = np.exp(2j * np.cumsum(beta * lengths))
        sums = np.concatenate([
            abs(np.exp(2j * np.outer(part, at)) @ (np.array(steps) * phase))
            for part in np.array_split(shifts, max(1, len(shifts) * len(at) // 1_000_000))
        ])
        power = np.tanh(sums) ** 2
        worst = max(worst, float(np.max(abs(power - power[len(power) // 2]))))
    return worst


def _other_beats(new, old):
    """S-matrices with the guided indices moved apart and together.

    Beating between modes makes power swing with length. Two runs near a maximum
    can agree although the phase between the modes still moves. Each index moves
    by its last change again, and by another quarter of that up or down in turn.
    In a coupler, up to 44% of a change was a change of the difference.
    """
    from .periodic import scatter

    march = getattr(new, "march", None)
    out = []
    for sign in (1, -1):
        moved = {}
        for a, b in zip(new.layers, old.layers):
            if id(a) not in moved:
                n, beta = min(a.count, b.count), a.beta.copy()
                step = (a.beta[:n] - b.beta[:n]).real
                beta[:n] += step + sign * abs(step) / 4 * (-1.0) ** np.arange(n)
                moved[id(a)] = replace(a, beta=beta)
        out.append([moved[id(a)] for a in new.layers])
    if march:
        return march.vary([[a.beta for a in layers] for layers in out])
    return [scatter(layers, new.lengths).s for layers in out]


def _mismatch(new, old):
    """Change in the loss at junctions, judged by how far the fields reach.

    The power through a junction can turn around as the basis gets finer, so
    two runs can agree by accident. The decay of the fields outside the core
    keeps moving in that case. Two decaying fields fit to 1 - ((a-b)/(a+b))².
    """
    def loss(solution):
        decay = np.array([np.sqrt(max(b.beta[0].real ** 2 - b.cutoff**2, 0.0)) if b.count else 0.0 for b in solution.layers])
        a, b = decay[:-1], decay[1:]
        return ((a - b) / np.maximum(a + b, 1e-12)) ** 2

    return min(1.0, float(np.sum(abs(loss(new) - loss(old)))))


def _radiation(new, old, sections):
    """Change in the loss of bends that the change in effective index implies.

    Light tunnels out of a bend of radius R at a rate that goes as
    exp(-2 R g³ / 3 b²), where b is the propagation constant and g the decay
    outside the core. A small change in index can therefore matter a lot.
    """
    def exponent(layer, radius):
        b = layer.beta[0].real
        return 2 / 3 * radius * max(b**2 - layer.cutoff**2, 0.0) ** 1.5 / b**2

    total = 0.0
    for a, b, section, length in zip(new.layers[1:-1], old.layers[1:-1], sections[1:-1], new.lengths):
        if section.curvature and a.count and b.count:
            radius = 1 / abs(section.curvature)
            total += 2 * a.beta[0].imag * length * abs(np.expm1(exponent(a, radius) - exponent(b, radius)))
    return min(1.0, float(total))


def _reach(solution):
    """Window margin that holds the field of the fundamental mode of both leads.

    The field decays outside the core, slowly for a weakly guiding one. This is
    2.5 decay lengths, where the power density is below 1%, up to 2 µm. Widening
    the window tests whether more is needed.
    """
    decay = min(np.sqrt(b.beta[0].real ** 2 - b.cutoff**2) for b in (solution.layers[0], solution.layers[-1]))
    return float(min(2.5 / decay, 2.0))


def _solve_vector(device, tolerance, *, excitation="all", margin=0.5, densities=None,
                  max_size=1500):
    """Raise harmonics per micrometer until powers settle, then widen the window.

    Settled means that port powers, their possible change from interference or
    field size, and any gain in power all stay within the tolerance. margin is the starting
    window around the core. It grows if the leads guide weakly.

    excitation="te0" keeps only modes that the fundamental quasi-TE mode can
    couple to, using each axis on which the whole device is symmetric. It gives
    the same TE0 powers in less time, and the remaining ports are renumbered.
    max_size bounds the number of basis functions and so the run time. densities
    are 3 to 10 by default. Bends start at 5, because the false decay of a
    coarse basis hides their loss.
    """
    if densities is None:
        densities = (5, 6.5, 8, 10) if any(s.curvature for s in device.sections) else (3, 4, 5, 6.5, 8, 10)
    if excitation not in ("all", "te0"):
        raise ValueError('excitation is "all" or "te0"')
    history, marched = [], []

    def run(density, margin):
        frame = _Frame.around(device, margin)
        model = frame.model(density, excitation)
        size = len(model._geometry[1])
        if size > max_size:
            return None
        for solution in marched:
            solution.march.forget()
        start = perf_counter()
        solved = _vector_run(frame, model, follow=True)
        marched[:] = [solved.solution] if getattr(solved.solution, "march", None) else []
        history.append(dict(density=density, margin=margin, size=size))
        if device.ports:
            history[-1]["port_overlap_error"] = solved.missing
        history[-1]["seconds"] = round(perf_counter() - start, 3)
        return solved

    def compare(new, old):
        note = history[-1]
        note["change"] = _change(new.s, old.s)
        note["fringes"] = _fringes(new.solution, old.solution)
        note["mismatch"] = _mismatch(new.solution, old.solution)
        # Modes of neighboring ports overlap, so only the whole leads show gain.
        note["gain"] = max(0.0, float(np.linalg.norm(new.solution.s, 2) ** 2 - 1))
        note["radiation"] = _radiation(new.solution, old.solution, device.sections)
        worst = max(note[k] for k in ("change", "fringes", "mismatch", "gain", "radiation"))
        if worst <= tolerance and max(layer.count for layer in new.solution.layers) > 1:
            others = _other_beats(new.solution, old.solution)
            note["beating"] = max(_change(new.to_ports @ s @ new.to_ports.T, new.s) for s in others)
            worst = max(worst, note["beating"])
        return worst

    def widen(density, margin):
        """A run that only tests or enlarges the window. None if it is not possible."""
        try:
            wide = run(density, margin)
            problem = "max_size reached"
        except ValueError as error:
            wide, problem = None, str(error)
        if wide is None:
            history.append(dict(density=density, margin=margin, error=problem))
        return wide

    def test_window(solution, density, margin, coarser):
        """The better of this result and one in a wider window, and the change. None if there is no room."""
        wide = widen(density, 1.5 * margin)
        if wide is not None:
            return wide, compare(wide, solution)
        # The effect of the window hardly depends on the resolution. Test it where a wider one fits.
        if coarser is not None:
            before, density, used = coarser
            if used != margin:
                before = widen(density, margin)
            wide = widen(density, 1.5 * margin) if before is not None else None
            if wide is not None:
                change = compare(wide, before)
                history[-1]["window_test_only"] = True
                return solution, change
        return solution, None

    floor, uncertainty, previous, best, tested, coarser, latest = margin, 1.0, None, None, False, None, None
    for density in densities:
        try:
            solution = run(density, margin)
        except ValueError as error:
            # Coarse bases can lack a clean guided mode. Finer ones recover. A
            # mode that reaches past the window can be missing as well.
            history.append(dict(density=density, margin=margin, error=str(error)))
            previous, margin = None, 1.25 * margin
            continue
        if solution is None:
            history.append(dict(density=density, margin=margin, error="max_size reached"))
            break
        best, reach = solution, _reach(solution.solution)
        coarser, latest = latest, (solution, density, margin)
        if margin < 0.8 * reach:
            margin, previous, uncertainty = reach, None, 1.0
            solution = widen(density, margin)
            if solution is None:
                continue
            best = solution
            latest = solution, density, margin
        if previous is not None:
            uncertainty = compare(solution, previous)
            if solution.neff.shape == previous.neff.shape:
                history[-1]["neff_change"] = float(np.max(abs(solution.neff - previous.neff)))
            if uncertainty <= tolerance:
                best, moved = test_window(solution, density, margin, coarser)
                tested = True
                uncertainty = max(uncertainty, 2 * tolerance if moved is None else moved, best.missing)
                if best is solution or moved <= tolerance:
                    break
                margin = floor = 1.5 * margin
                solution = best
                latest = solution, density, margin
        previous = solution
        # Coarse runs exaggerate how far the field reaches.
        margin = max(floor, min(margin, _reach(solution.solution)))
    if best is None:
        raise ValueError(f"No usable solution. Last problem: {history[-1].get('error')}. A weakly guiding or thin "
                         "core needs a larger margin, and a large window needs a larger max_size")
    if previous is not None and not tested and len(densities) > 1:
        # The densities ran out first. The window still needs a test.
        best, moved = test_window(*latest, coarser)
        uncertainty = max(uncertainty, 2 * tolerance if moved is None else moved, best.missing)
    return Result(best.s, best.names, device.wavelength, "vector", uncertainty, tolerance, best.neff, history,
                  symmetry=best.symmetry)


def _solve_modes(device, tolerance, *, num_modes=1, spacing=0.03, margin=0.8, closure="dual", mode_buffer=0,
                 refine=True):
    """Finite difference modes joined by EME, on two grids unless refine is false.

    spacing is the step of the coarser grid. The result comes from the finer
    one, with 0.7 times the step.
    """
    first = _modes_once(device, spacing, num_modes, margin, closure, mode_buffer)
    if not refine:
        s, names, neff, gap, note = first
        return Result(s, names, device.wavelength, "fd_modes", gap, tolerance, neff, [note])
    s, names, neff, gap, note = _modes_once(device, 0.7 * spacing, num_modes, margin, closure, mode_buffer)
    change = note["grid_change"] = _change(s, first[0])
    return Result(s, names, device.wavelength, "fd_modes", max(gap, change), tolerance, neff, [first[-1], note])


def _modes_once(device, spacing, num_modes, margin, closure, mode_buffer):
    from .eme import EME
    from .fd import MSEMpy
    from .models import Layer
    from .scattering import traces
    from .tools import get_epsfunc

    if any(s.curvature for s in device.sections):
        raise ValueError('Bends need the "vector" method')
    sections, ports, core = device._centered()
    start = perf_counter()
    axes = []
    for size in core:
        half = size / 2 + margin
        axes.append(np.linspace(-half, half, 2 * int(np.ceil(half / spacing)) + 1))
    x, y = axes
    cells = [(a[1:] + a[:-1]) / 2 for a in axes]
    solvers = {}
    for section in {*sections, *(p.section for p in ports)}:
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
    names = _names(*counts)
    if ports:
        alone = {}
        for p in ports:
            layer = Layer(solvers[p.section], max(p.modes, 1), device.wavelength, 0.0)
            alone[p.name] = eme.cache.activate(layer, 0).modes

        def overlap(side, port):
            lead = ends[side == "right"].modes[: counts[side == "right"]]
            (ea, ha), (eb, hb) = traces(alone[port.name]), traces(lead)
            return (ha.conj().T @ eb + ea.conj().T @ hb).conj() / 2

        c, names, missing = _port_matrix(ports, counts, overlap)
        s = c.conj() @ s @ c.T
        # Amplitudes of the lead modes in each port mode can add up in phase.
        gap = float(np.max((abs(c) @ np.sqrt(eme.missing_light)) ** 2))
        gap = max(gap, missing)
        neff = [np.real([m.neff for m in alone[p.name][: p.modes]]) for p in ports]
    note = dict(num_modes=num_modes, grid=[len(x), len(y)], seconds=round(perf_counter() - start, 3),
                missing_light=gap)
    return s, names, np.concatenate(neff), gap, note
