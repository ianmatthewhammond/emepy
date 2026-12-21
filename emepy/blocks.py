"""The standard blocks for emepy.graph. Dimensions are in micrometers."""

from dataclasses import dataclass, replace

import numpy as np

from . import network, spectral
from .device import Device, Result
from .graph import Operation, register, register_kind
from .sections import CrossSection


@dataclass(frozen=True)
class Network:
    """A scattering matrix with every internal channel and its two port bases.

    Use mode objects for physical bases, and integer counts for a circuit whose
    port order and normalization are known to match.
    """

    s: np.ndarray
    left: object
    right: object


@dataclass(frozen=True)
class Ports:
    """A scattering matrix between external ports, left ones first."""

    s: np.ndarray
    left: int
    right: int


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
    if not hasattr(side, "beta"):
        raise TypeError("Expected a modal basis or integer channel count")
    return len(side.beta)


def _count(side):
    return int(side.count) if hasattr(side, "beta") else _size(side)


def _match(a, b):
    if a is b:
        return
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


def _from_data(cls):
    return lambda value: cls(**value) if isinstance(value, dict) else value


for _name, _summary, _positive in (
    ("width", "Full width in µm", True),
    ("length", "Length along z in µm", False),
    ("wavelength", "Vacuum wavelength in µm", True),
    ("index", "Refractive index", True),
    ("power", "Fraction of the incident power", False),
):
    register_kind(_name, _summary, _number(_name, positive=_positive), scalar=True)
register_kind("section", "Cross-section, or the plain data from CrossSection.data()", _instance(CrossSection),
              _from_data(CrossSection))
register_kind("device", "Sections with lengths, or the plain data from Device.data()", _instance(Device),
              _from_data(Device))
register_kind("result", "Solved device with its uncertainty", _instance(Result))
register_kind("modes", "Complete set of modes of one section, including decaying ones", _check_modes)
register_kind("guided", "A few finite difference modes of one section", _instance(Guided))
register_kind("network", "Scattering matrix with all internal channels", _check_matrix(Network))
register_kind("ports", "Scattering matrix between external ports", _check_matrix(Ports))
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


def _join(first, second):
    if first.sections[-1] != second.sections[0]:
        raise ValueError("The right lead of the first device must equal the left lead of the second")
    if first.wavelength != second.wavelength:
        raise ValueError("Devices must share a wavelength")
    return Device(first.sections[:-1] + second.sections[1:], first.lengths + second.lengths, first.wavelength)


def _mirror(device):
    return replace(device, sections=device.sections[::-1], lengths=device.lengths[::-1])


# Whole-device solve

def _solve(device, *, method="vector", tolerance=0.005, excitation="all", num_modes=1):
    options = dict(excitation=excitation) if method == "vector" else dict(num_modes=num_modes)
    return device.solve(method, tolerance=tolerance, **options)


def _result_network(result, *, channels=1):
    left = sum(p.startswith("left") for p in result.ports)
    right = len(result.ports) - left
    if type(channels) is not int or not 1 <= channels <= min(left, right):
        raise ValueError(f"channels must be between 1 and {min(left, right)}")
    keep = np.r_[:channels, left + np.arange(channels)]
    return Network(result.s[np.ix_(keep, keep)], channels, channels)


def _result_power(result, *, source="left@0", out="right@0"):
    if source not in result.ports or out not in result.ports:
        raise ValueError(f"Ports are {result.ports}")
    return result.power(out, source)


# Layouts. gdsfactory is imported only when a component is requested.

def _check_layout(value):
    from .layout import Layout

    _instance(Layout)(value)


def _component(wavelength, *, component, settings=None, indices=None, modes=1):
    import gdsfactory as gf
    from .layout import from_component

    if component not in gf.get_active_pdk().cells:
        raise ValueError(f"The active PDK has no component named {component!r}")
    drawn = gf.get_component(component, settings=settings or {})
    return from_component(drawn, wavelength=wavelength, indices=indices, modes=modes)


def _slice(layout, *, slice_length=0.5):
    return layout.device(slice_length)


def _solve_layout(layout, *, method="vector", tolerance=0.01, slice_length=0.5, num_modes=1):
    options = {} if method == "vector" else dict(num_modes=num_modes)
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


def _guided_interface(l, r, *, method="dual"):
    from .scattering import junction

    if l.layer.wavelength != r.layer.wavelength:
        raise ValueError("Both sides need the same wavelength")
    return Network(junction(l.layer.modes, r.layer.modes, method=method), l, r)


def _propagate(m, length):
    phase = np.exp(1j * m.beta * length)
    return Network(network.through(len(phase)) * np.tile(phase, 2), m, m)


def _star(a, b):
    _match(a.right, b.left)
    return Network(network.star(a.s, b.s, _size(a.right)), a.left, b.right)


def _repeat(cell, *, count):
    _match(cell.left, cell.right)
    out = None
    while count:
        if count & 1:
            out = cell if out is None else _star(out, cell)
        count >>= 1
        if count:
            cell = _star(cell, cell)
    return out


# Reading results

def _ports(net):
    n, m = _count(net.left), _count(net.right)
    if min(n, m) < 1:
        raise ValueError("No open channel in a lead")
    idx = np.r_[:n, _size(net.left) + np.arange(m)]
    return Ports(net.s[np.ix_(idx, idx)], n, m)


def _power(ports, *, source=0, target=None):
    if target is None:
        target = ports.left
    if any(type(k) is not int or not 0 <= k < len(ports.s) for k in (source, target)):
        raise ValueError("Unknown external port")
    return float(abs(ports.s[target, source]) ** 2)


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


_WAVELENGTH = {"wavelength": "Vacuum wavelength in µm. Use the same value on every block of a device"}
_MATERIAL = {"height": "Core height in µm", "core": "Core index", "clad": "Cladding index"}

for _name, _op in {
    "material": Operation(("wavelength",), "index", _material, "Refractive index of a built-in material.",
                          {"name": "si or sio2"}),
    "strip": Operation(("width",), "section", _strip, "Rectangular core in a uniform cladding.",
                       {**_MATERIAL, "x": "Center in µm", "y": "Center in µm"}),
    "segment": Operation(("section", "length"), "device", _segment, "One uniform section between matching leads.",
                         _WAVELENGTH),
    "taper": Operation(("width", "width", "length"), "device", _taper, "Linear strip taper cut into equal slices.",
                       {**_MATERIAL, **_WAVELENGTH, "slices": "Number of uniform slices. Increase until powers settle"}),
    "join": Operation(("device", "device"), "device", _join, "Two devices end to end. Their shared lead must be equal."),
    "mirror": Operation(("device",), "device", _mirror, "The same device entered from the other side."),
    "solve": Operation(("device",), "result", _solve,
                       "Solve a whole device and estimate the uncertainty. The simplest and safest choice.",
                       {"method": "vector refines itself. modes is faster on wide sections and approximate",
                        "tolerance": "Target change in port powers",
                        "excitation": "all, or te0 for modes that TE0 can couple to. vector only",
                        "num_modes": "Modes per section. modes only"}),
    "component": Operation(("wavelength",), "layout", _component,
                           "Read a component of the active gdsfactory PDK. Its ports must face west or east.",
                           {"component": "Name in the PDK, such as mmi1x2", "settings": "Component parameters",
                            "indices": "Index of each material name. Default from the PDK",
                            "modes": "Modes reported for each port"}),
    "slice": Operation(("layout",), "device", _slice, "Cut a layout into uniform sections.",
                       {"slice_length": "Longest slice in µm"}),
    "solve_layout": Operation(("layout",), "result", _solve_layout,
                              "Solve a layout, refining both the solver and the slices.",
                              {"method": "vector refines itself. modes is faster and approximate",
                               "tolerance": "Target change in port powers", "slice_length": "First slice length in µm",
                               "num_modes": "Modes per section. modes only"}),
    "result_power": Operation(("result",), "power", _result_power, "Power between two ports of a solved device.",
                              {"source": "Incident port", "out": "Outgoing port"}),
    "result_network": Operation(("result",), "network", _result_network,
                                "Keep the lowest modes of a solved device as a circuit element.",
                                {"channels": "Modes kept on each side"}),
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
                                  {"method": "dual keeps unresolved light, admittance absorbs it. Compare both"}),
    "propagate": Operation(("modes|guided", "length"), "network", _propagate, "Uniform section of a given length."),
    "star": Operation(("network", "network"), "network", _star,
                      "Connect two networks, including reflections between them."),
    "repeat": Operation(("network",), "network", _repeat, "Many equal cells in a row, by doubling.",
                        {"count": "Number of cells"}),
    "ports": Operation(("network",), "ports", _ports, "Keep only channels that leave the device."),
    "power": Operation(("ports",), "power", _power, "Power between two ports, numbered left first.",
                       {"source": "Incident port number", "target": "Outgoing port number. Default first right port"}),
    "audit": Operation(("ports",), "report", _audit, "Gain, reciprocity and missing power of a solved network."),
}.items():
    register(_name, _op)
