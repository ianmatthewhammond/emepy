"""The standard blocks for emepy.graph. Dimensions are in micrometers."""

from dataclasses import dataclass, replace

import numpy as np

from . import network, spectral
from .device import Device, Result
from .graph import Operation, register, register_kind, rename
from .sections import CrossSection


@dataclass(frozen=True)
class Network:
    """A scattering matrix with every internal channel and its two port bases.

    Use mode objects for physical bases and Channels for solved devices. Integer
    counts are for a circuit whose ports are known to match.
    """

    s: np.ndarray
    left: object
    right: object


@dataclass(frozen=True)
class Channels:
    """The lowest modes of a lead, which only connect to the same modes of an equal lead.

    symmetry says on which axes the solve kept only even modes.
    """

    neff: tuple
    section: CrossSection
    wavelength: float
    symmetry: tuple = (False, False)

    @property
    def count(self):
        return len(self.neff)


@dataclass(frozen=True)
class Ports:
    """A scattering matrix between named ports, such as left@0. s[out, in] follows names."""

    s: np.ndarray
    names: tuple


@dataclass(frozen=True)
class Guided:
    """A few finite difference modes. They do not form a complete basis."""

    layer: object

    @property
    def beta(self):
        return self.layer.beta

    @property
    def count(self):
        return self.layer.num_modes


def _size(side):
    if isinstance(side, (int, np.integer)) and not isinstance(side, bool):
        if side <= 0:
            raise ValueError("Need positive circuit port counts")
        return int(side)
    if isinstance(side, Channels):
        return side.count
    if not hasattr(side, "beta"):
        raise TypeError("Expected a modal basis, Channels or an integer channel count")
    return len(side.beta)


def _count(side):
    return int(side.count) if hasattr(side, "beta") else _size(side)


def _match(a, b):
    if a is b:
        return
    if isinstance(a, Channels) and isinstance(b, Channels):
        if a.wavelength != b.wavelength:
            raise ValueError(f"Cannot connect devices solved at {a.wavelength} and {b.wavelength} µm")
        if a.section != b.section or a.count != b.count:
            raise ValueError("The leads that meet must have equal cross-sections and numbers of modes")
        # An even solve skips modes, so mode 1 can mean different modes on each side.
        if (a.count > 1 and a.symmetry != b.symmetry) or np.max(np.abs(np.subtract(a.neff, b.neff))) > 0.05:
            raise ValueError("The two solves kept different modes of the lead. Use the same excitation on both")
        return
    if isinstance(a, Channels) != isinstance(b, Channels):
        raise ValueError("A solved device only connects to another solved device")
    if not hasattr(a, "beta") and not hasattr(b, "beta") and _size(a) == _size(b):
        return
    raise ValueError("Incompatible port bases. Share a modes node or insert an interface")


# Values

def _number(name, *, positive=False):
    def check(value):
        x = np.asarray(value)
        if x.ndim or x.dtype.kind not in "iuf" or not np.isfinite(x) or x < 0 or (positive and x == 0):
            raise ValueError(f"Invalid scalar {name}")

    return check


def _check_modes(value):
    n = _size(value)
    if (
        not hasattr(value, "beta")
        or n < 1
        or np.shape(value.beta) != (n,)
        or value.e.shape != (n, n)
        or value.h.shape != (n, n)
        or not 0 <= value.count <= n
        or not all(np.isfinite(x).all() for x in (value.beta, value.e, value.h))
    ):
        raise ValueError("Need finite complete modal traces")


def _instance(cls):
    def check(value):
        if not isinstance(value, cls):
            raise TypeError(f"Expected a {cls.__name__}, got {type(value).__name__}")

    return check


def _check_matrix(cls):
    def check(value):
        _instance(cls)(value)
        n = _size(value.left) + _size(value.right)
        if np.shape(value.s) != (n, n) or not np.isfinite(value.s).all():
            raise ValueError("Matrix shape or entries incompatible with the declared ports")

    return check


def _check_ports(value):
    _instance(Ports)(value)
    n = len(value.names)
    if len(set(value.names)) != n or np.shape(value.s) != (n, n) or not np.isfinite(value.s).all():
        raise ValueError("Matrix shape or entries incompatible with the port names")


def _from_data(cls):
    def read(value):
        if not isinstance(value, dict):
            return value
        try:
            return cls(**value)
        except TypeError as error:
            # Python's own message names constructors that a recipe never sees.
            raise ValueError(f"This is not the data of a {cls.__name__}. Read kinds() for its form") from error

    return read


for _name, _summary, _positive in (
    ("width", "Full width in µm", True),
    ("length", "Length along z in µm", False),
    ("wavelength", "Vacuum wavelength in µm", True),
    ("index", "Refractive index, real and positive", True),
    ("power", "Fraction of the incident power", False),
):
    register_kind(_name, _summary, _number(_name, positive=_positive), scalar=True)
_SECTION = '{"blocks": [{"x": [low, high], "y": [low, high], "index": n}, ...], "background": n}'
register_kind("section", f"Cross-section. As data {_SECTION}, in µm. null is no limit and later blocks cover earlier ones. "
              "Add \"curvature\" (one over the radius, positive toward +x) and \"axis\" (x of the path) for a bend", _instance(CrossSection),
              _from_data(CrossSection))
register_kind("device", 'Sections along z. As data {"sections": [section, ...], "lengths": [...], "wavelength": 1.55}. '
              "The first and last section are leads and get no length. For leads with several waveguides add "
              '"ports": [{"name": "o1", "side": "left", "section": the waveguide alone, "modes": 1}, ...]', _instance(Device),
              _from_data(Device))
register_kind("result", "Solved device with its uncertainty", _instance(Result))
register_kind("modes", "Complete set of modes of one section, including decaying ones", _check_modes)
register_kind("guided", "An incomplete set of modes of one section, which cannot be matched exactly", _instance(Guided))
register_kind("network", "Scattering matrix with all internal channels", _check_matrix(Network))
register_kind("ports", "Scattering matrix between named ports, such as left@0", _check_ports)
register_kind("derivatives", "A value and the slope for each varied input, as value and slopes")
register_kind("report", "Plain dictionary of checks")
register_kind("series", "Plain dictionary of lists, one entry per point")


# Geometry

def _strip(width, *, height=0.22, core, clad, x=0.0, y=0.0):
    return CrossSection.strip(width, height, core=core, clad=clad, x=x, y=y)


def _material(wavelength, *, name):
    from .materials import Si, SiO2

    materials = {"si": Si, "sio2": SiO2}
    if name not in materials:
        raise ValueError(f"Known materials are {sorted(materials)}")
    return float(np.real(materials[name](wavelength)))


def _segment(section, length, *, wavelength=1.55):
    return Device([section] * 3, [length], wavelength)


def _taper(left, right, length, *, slices=20, height=0.22, core, clad, wavelength=1.55):
    if type(slices) is not int or slices < 1:
        raise ValueError("slices is a positive integer")
    widths = left + (right - left) * (np.arange(slices) + 0.5) / slices
    sections = [CrossSection.strip(w, height, core=core, clad=clad) for w in (left, *widths, right)]
    return Device(sections, [length / slices] * slices, wavelength)


def _arc(section, radius, *, angle=90.0, wavelength=1.55):
    from .bends import arc

    return arc(section, radius, angle, wavelength=wavelength)


def _euler_bend(section, radius, *, angle=90.0, p=1.0, slices=20, wavelength=1.55):
    from .bends import euler

    return euler(section, radius, angle, p=p, slices=slices, wavelength=wavelength)


def _join(first, second):
    if first.sections[-1] != second.sections[0]:
        raise ValueError("The right lead of the first device must equal the left lead of the second")
    if first.wavelength != second.wavelength:
        raise ValueError("Devices must share a wavelength")
    if bool(first.ports) != bool(second.ports):
        raise ValueError("Name the ports of both devices, or of neither")
    ports = [p for p in first.ports if p.side == "left"] + [p for p in second.ports if p.side == "right"]
    return Device(first.sections[:-1] + second.sections[1:], first.lengths + second.lengths, first.wavelength, ports)


def _repeat_device(cell, *, count):
    if type(count) is not int or count < 1:
        raise ValueError("count is a positive integer")
    if cell.sections[0] != cell.sections[-1]:
        raise ValueError("Both leads of a repeated cell must be equal")
    return replace(cell, sections=(cell.sections[0], *cell.sections[1:-1] * count, cell.sections[-1]),
                   lengths=cell.lengths * count)


def _bloch_modes(network, period, *, count=2):
    from .periodic import bloch

    _match(network.left, network.right)
    if not hasattr(network.left, "count") or not hasattr(network.left, "beta") or not period > 0:
        raise ValueError("Bloch modes need a cell between complete mode sets, and a positive period")
    wavelength = network.left.model.wavelength if hasattr(network.left, "model") else network.left.trace_space[-1]
    found = bloch(network.s, network.left, period, wavelength, count)
    return dict(index=found.index.tolist(), loss_per_period=found.loss.tolist(), guided_share=found.guided.tolist())


def _reverse(device):
    ports = [replace(p, side="right" if p.side == "left" else "left") for p in device.ports]
    return replace(device, sections=device.sections[::-1], lengths=device.lengths[::-1], ports=ports)


# Whole-device solve

def _solve(device, *, method="vector", tolerance=0.005, excitation="all", num_modes=1, port_modes=None):
    if method == "vector" and num_modes != 1 or method != "vector" and excitation != "all":
        raise ValueError("excitation belongs to method vector, and num_modes to fd_modes")
    options = dict(excitation=excitation) if method == "vector" else dict(num_modes=num_modes)
    return device.solve(method, tolerance=tolerance, port_modes=port_modes, **options)


def _result_network(result, *, modes_per_side=1):
    left = sum(p.startswith("left@") for p in result.ports)
    right = sum(p.startswith("right@") for p in result.ports)
    if left + right != len(result.ports) or not left or len(result.leads) != 2:
        raise ValueError("Only devices with ports named left@0, right@0 and so on can become a circuit element")
    count = modes_per_side
    if type(count) is not int or not 1 <= count <= min(left, right):
        raise ValueError(f"modes_per_side must be between 1 and {min(left, right)}")
    keep = np.r_[:count, left + np.arange(count)]
    neff = np.split(np.real(result.neff), [left])
    sides = [Channels(tuple(map(float, n[:count])), lead.centered(), result.wavelength, tuple(result.symmetry))
             for lead, n in zip(result.leads, neff)]
    return Network(result.s[np.ix_(keep, keep)], *sides)


# Layouts. gdsfactory is imported only when a component is requested.

def _check_layout(value):
    from .layout import Layout

    _instance(Layout)(value)


def _component(wavelength, *, component, settings=None, indices=None, port_modes=1, path=None):
    import gdsfactory as gf
    from .layout import from_component

    if component not in gf.get_active_pdk().cells:
        raise ValueError(f"The active PDK has no component named {component!r}")
    drawn = gf.get_component(component, settings=settings or {})
    return from_component(drawn, wavelength=wavelength, indices=indices, port_modes=port_modes, path=path)


def _slice(layout, *, slice_length=0.5):
    return layout.device(slice_length)


def _solve_layout(layout, *, method="vector", tolerance=0.01, slice_length=0.5, excitation=None, num_modes=1):
    if method == "vector" and num_modes != 1 or method != "vector" and excitation is not None:
        raise ValueError("excitation belongs to method vector, and num_modes to fd_modes")
    options = dict(excitation=excitation) if method == "vector" else dict(num_modes=num_modes)
    return layout.solve(method, tolerance=tolerance, slice_length=slice_length, **options)


register_kind("layout", "A gdsfactory component read with its layer stack", _check_layout)


# Modes

def _strip_modes(width, *, order=(10, 8), box=(2.6, 2.2), wavelength=1.55, height=0.22, core=None, clad=None):
    return spectral.Strip(tuple(order), tuple(box), wavelength, height, core, clad).modes(width)


def _vector_modes(section, *, order=(10, 9), box=(1.6, 1.4), padding=0.5, stretch=1.0, symmetry=(False, False),
                  wavelength=1.55):
    from .vector import Vector

    return Vector(tuple(order), tuple(box), padding, stretch, tuple(symmetry), wavelength,
                  core=section.background, clad=section.background).modes(section)


def _fd_modes(section, *, num_modes=1, box=(3.0, 2.0), spacing=0.03, wavelength=1.55):
    from .fd import MSEMpy
    from .models import ActivatedLayer
    from .tools import get_epsfunc

    x, y = (np.linspace(-b / 2, b / 2, int(np.ceil(b / spacing)) + 1) for b in box)
    cells = [(a[1:] + a[:-1]) / 2 for a in (x, y)]
    eps = get_epsfunc(None, None, None, None, None, None, profile=section.average_index(x, y),
                      nx=cells[0], ny=cells[1])
    solver = MSEMpy(wl=wavelength, x=x, y=y, epsfunc=eps, num_modes=num_modes).solve()
    modes = [solver.get_mode(i) for i in range(num_modes)]
    for mode in modes:
        if abs(np.imag(mode.neff)) > 1e-8 or np.real(mode.neff) <= 0:
            raise ValueError("Requested more modes than propagate. Reduce num_modes")
        mode.zero_phase()
    return Guided(ActivatedLayer(modes, wavelength, 0.0))


# Joining sections

def _interface(l, r):
    if l is not r and (
        getattr(l, "trace_space", None) is None or l.trace_space != getattr(r, "trace_space", None)
    ):
        raise ValueError("Incompatible trace spaces. Match transverse basis, grid and wavelength")
    if _size(l) != _size(r):
        raise ValueError("Trace spaces must have the same dimension")
    return Network(spectral.interface(l, r), l, r)


def _guided_interface(l, r, *, closure="dual"):
    from .scattering import junction

    if l.layer.wavelength != r.layer.wavelength:
        raise ValueError("Both sides need the same wavelength")
    return Network(junction(l.layer.modes, r.layer.modes, method=closure), l, r)


def _propagate(m, length):
    phase = np.exp(1j * m.beta * length)
    return Network(network.through(len(phase)) * np.tile(phase, 2), m, m)


def _cascade(a, b):
    _match(a.right, b.left)
    return Network(network.star(a.s, b.s, _size(a.right)), a.left, b.right)


def _repeat(cell, *, count):
    _match(cell.left, cell.right)
    out = None
    while count:
        if count & 1:
            out = cell if out is None else _cascade(out, cell)
        count >>= 1
        if count:
            cell = _cascade(cell, cell)
    return out


# Reading results

def _ports(net):
    n, m = _count(net.left), _count(net.right)
    if min(n, m) < 1:
        raise ValueError("No open channel in a lead")
    idx = np.r_[:n, _size(net.left) + np.arange(m)]
    names = [f"left@{i}" for i in range(n)] + [f"right@{i}" for i in range(m)]
    return Ports(net.s[np.ix_(idx, idx)], tuple(names))


def _power(solved, *, source="left@0", out="right@0"):
    names = solved.ports if isinstance(solved, Result) else solved.names
    for port in (source, out):
        if port not in names:
            raise ValueError(f"No port {port!r}. Ports are {list(names)}")
    return float(abs(solved.s[names.index(out), names.index(source)]) ** 2)


def _audit(ports):
    s = ports.s
    out = np.sum(abs(s) ** 2, axis=0)
    return dict(
        max_gain=float(np.linalg.norm(s, 2) ** 2),
        reciprocity_error=float(np.max(abs(s - s.T))),
        missing_power=(1 - out).tolist(),
    )


def _uncertainty(result):
    return dict(uncertainty=result.uncertainty, tolerance=result.tolerance, converged=result.converged)


_OPTION_KINDS = {"wavelength": "wavelength", "core": "index", "clad": "index", "height": "length"}
_WAVELENGTH = {"wavelength": "Vacuum wavelength in µm. Use the same value on every block of a device"}
_MATERIAL = {"height": "Core height in µm", "core": "Core index", "clad": "Cladding index"}

for _name, _op in {
    "material": Operation(("wavelength",), "index", _material, "Refractive index of a built-in material.",
                          {"name": "Material"}, choices={"name": ("si", "sio2")}),
    "strip": Operation(("width",), "section", _strip, "Rectangular core in a uniform cladding.",
                       {**_MATERIAL, "x": "Center in µm", "y": "Center in µm"}),
    "segment": Operation(("section", "length"), "device", _segment, "One uniform section between matching leads.",
                         _WAVELENGTH),
    "linear_strip_taper": Operation(("width", "width", "length"), "device", _taper,
                                    "Linear strip taper cut into equal slices.",
                                    {**_MATERIAL, **_WAVELENGTH, "slices": "Number of uniform slices. Increase until powers settle"}),
    "arc": Operation(("section", "length"), "device", _arc,
                     "A circular bend of a given radius between straight guides, with its radiation loss.",
                     {**_WAVELENGTH, "angle": "Degrees. Positive turns toward +x"}),
    "euler_bend": Operation(("section", "length"), "device", _euler_bend,
                            "A bend whose curvature rises and falls evenly. The length is its smallest radius.",
                            {**_WAVELENGTH, "angle": "Degrees. Positive turns toward +x",
                             "p": "Part of the angle turned while the curvature changes, above 0 and at most 1",
                             "slices": "Uniform steps in each ramp. Increase until powers settle"}),
    "join": Operation(("device", "device"), "device", _join, "Two devices end to end. Their shared lead must be equal."),
    "repeat_device": Operation(("device",), "device", _repeat_device,
                               "The same device many times in a row, such as one period of a grating. Solving 1000 "
                               "periods costs little more than solving a few.", {"count": "Number of repetitions"}),
    "reverse_device": Operation(("device",), "device", _reverse, "The same device entered from the other side."),
    "solve": Operation(("device",), "result", _solve,
                       "Solve a whole device and estimate the uncertainty. The simplest and safest choice.",
                       {"method": "vector refines itself. fd_modes is faster on wide sections, approximate and never converged",
                        "tolerance": "Target change in port powers",
                        "excitation": "all, or te0 for modes that TE0 can couple to. Only for method vector",
                        "port_modes": "Lowest modes reported for each lead, and judged for convergence. Default all. "
                                      "Use 1 for bends unless higher modes matter",
                        "num_modes": "Modes per section. Only for method fd_modes"},
                       choices={"method": ("vector", "fd_modes"), "excitation": ("all", "te0")}),
    "component": Operation(("wavelength",), "layout", _component,
                           "Read a component of the active gdsfactory PDK. Its ports face west or east, or it is a "
                           "single waveguide with bends.",
                           {"component": "Name in the PDK, such as mmi1x2", "settings": "Component parameters",
                            "indices": "Index of each material name. Default from the PDK",
                            "port_modes": "Modes reported for each port",
                            "path": "Points along the middle of a bend, from port to port. Default read from the outline"}),
    "slice_layout": Operation(("layout",), "device", _slice, "Cut a layout into uniform sections.",
                              {"slice_length": "Longest slice in µm"}),
    "solve_layout": Operation(("layout",), "result", _solve_layout,
                              "Solve a layout, refining both the solver and the slices.",
                              {"method": "vector refines itself. fd_modes is faster, approximate and never converged",
                               "tolerance": "Target change in port powers", "slice_length": "First slice length in µm",
                               "excitation": "all, or te0 for modes that TE0 can couple to. Default te0, or all with "
                                             "several port_modes. Only for method vector",
                               "num_modes": "Modes per section. Only for method fd_modes"},
                              choices={"method": ("vector", "fd_modes"), "excitation": ("all", "te0")}),
    "result_network": Operation(("result",), "network", _result_network,
                                "Keep the lowest modes of a solved device as a circuit element.",
                                {"modes_per_side": "Modes kept on each side"}),
    "uncertainty": Operation(("result",), "report", _uncertainty, "Whether a solved device met its tolerance."),
    "strip_modes": Operation(("width",), "modes", _strip_modes,
                             "Complete modes of a centered strip in a closed box. Fast. Converge order and box.",
                             {**_MATERIAL, **_WAVELENGTH, "order": "Harmonics per axis", "box": "Window in µm"}),
    "vector_modes": Operation(("section",), "modes", _vector_modes,
                              "Complete modes of any section with open boundaries. Converge order, box and padding.",
                              {**_WAVELENGTH, "order": "Harmonics per axis", "box": "Physical window in µm",
                               "padding": "Absorbing layer in µm", "stretch": "Absorption strength",
                               "symmetry": "Keep modes with Ex even in x and in y"}),
    "fd_modes": Operation(("section",), "guided", _fd_modes,
                          "The first few modes on a finite difference grid. Join them with guided_interface.",
                          {**_WAVELENGTH, "num_modes": "Number of modes", "box": "Window in µm", "spacing": "Grid step in µm"}),
    "interface": Operation(("modes", "modes"), "network", _interface,
                           "Exact field matching between two complete mode sets with the same settings."),
    "guided_interface": Operation(("guided", "guided"), "network", _guided_interface,
                                  "Approximate matching of a few modes.",
                                  {"closure": "dual returns unresolved light, admittance absorbs it"},
                                  choices={"closure": ("dual", "admittance", "balanced")}),
    "propagate": Operation(("modes|guided", "length"), "network", _propagate, "Uniform section of a given length."),
    "cascade": Operation(("network", "network"), "network", _cascade,
                         "Connect two networks, including reflections between them."),
    "repeat": Operation(("network",), "network", _repeat, "Many equal cells in a row, by doubling.",
                        {"count": "Number of cells"}),
    "bloch_modes": Operation(("network", "length"), "report", _bloch_modes,
                             "Waves of an endless grating, from one cell of the given period. The index is folded into "
                             "the first Brillouin zone. A large loss per period means a stop band or radiation.",
                             {"count": "Number of waves, the one most like the fundamental mode first"}),
    "ports": Operation(("network",), "ports", _ports, "Keep only channels that leave the device."),
    "power": Operation(("result|ports",), "power", _power, "Power fraction from one port to another.",
                       {"source": "Incident port, side and mode number", "out": "Outgoing port"}),
    "audit": Operation(("ports",), "report", _audit, "Gain, reciprocity and missing power of a solved network."),
}.items():
    # The same option names hold the same kind of value in every block.
    described = _op.describe()["options"]
    register(_name, replace(_op, option_kinds={k: v for k, v in _OPTION_KINDS.items() if k in described}))

rename("star", "cascade")
rename("mirror", "reverse_device")
rename("taper", "linear_strip_taper")
rename("result_network", "result_network", {"channels": "modes_per_side"})
rename("guided_interface", "guided_interface", {"method": "closure"})
