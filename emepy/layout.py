"""Optional gdsfactory adapter for collinear strip straights and linear tapers."""
from dataclasses import dataclass

import numpy as np
from shapely.geometry import Polygon

from .eme import EME
from .fd import MSEMpy
from .models import Layer


@dataclass(frozen=True)
class Strip:
    """Micrometre geometry. Each pair is (width, length) in propagation order."""

    names: tuple
    planes: tuple
    zmin: float
    thickness: float
    core_index: float
    cladding_index: float
    sections: tuple

    def layers(self, *, wavelength=1.55, num_modes=1, mesh=128, span=3.0):
        """Center both transverse axes on the core in a square window."""
        if span <= max(self.thickness, *(w for w, _ in self.sections)):
            raise ValueError("span must enclose the strip")
        return [
            Layer(
                MSEMpy(wl=wavelength, width=width, thickness=self.thickness,
                       core_index=self.core_index, cladding_index=self.cladding_index,
                       num_modes=num_modes, mesh=mesh, cladding_width=span,
                       cladding_thickness=span),
                num_modes, wavelength, length,
            )
            for width, length in self.sections
        ]

    def solve(self, *, num_modes=1, **options):
        """Return the SAX dense pair (S[out, in], port_map) at one wavelength."""
        layers = self.layers(num_modes=num_modes, **options)
        s = np.asarray(EME(layers=layers, quiet=True).s_parameters())
        names = [f"{port}@{i}" for port in self.names for i in range(num_modes)]
        if s.shape == (1, len(names), len(names)):
            s = s[0]
        if s.shape != (len(names), len(names)):
            raise ValueError("The solver did not return every requested port mode")
        return s, {name: i for i, name in enumerate(names)}


def from_component(component, layer_stack, *, indices, cells=10, ports=("o1", "o2"),
                   core="core", clad="clad", box="box", vertical_walls=False):
    """Read a single strip from a gdsfactory 9 Component and LayerStack.

    The stack supplies the core geometry and top/bottom material names.
    indices maps names to scalar refractive indices at the solve wavelength.
    A nonzero sidewall angle requires explicit vertical_walls=True.
    """
    from gdsfactory.pdk import get_layer_tuple

    optical = [p for p in component.ports if p.port_type == "optical"]
    if len(optical) != 2:
        raise ValueError("Expected exactly two optical ports")
    left, right = sorted(optical, key=lambda p: p.center[0])
    names = (left.name, right.name)
    if names != tuple(ports) or names[0] == names[1] or any(
        not name or "@" in name or "," in name for name in names
    ):
        raise ValueError("Expected distinct left and right port labels in propagation order")
    if (left.orientation, right.orientation) != (180, 0) or left.center[1] != right.center[1]:
        raise ValueError("Expected collinear optical ports with outward orientations 180 and 0")
    if not isinstance(cells, int) or cells < 1:
        raise ValueError("cells must be a positive integer")

    level, upper, lower = (layer_stack.layers[k] for k in (core, clad, box))
    if level.sidewall_angle and not vertical_walls:
        raise ValueError("Set vertical_walls=True to approximate sloping sidewalls")
    if level.bias or level.z_to_bias:
        raise ValueError("Biased core profiles are unsupported")
    n, background, bottom = (float(indices[l.material]) for l in (level, upper, lower))
    if background != bottom or not np.isfinite([n, background]).all() or not n > background > 0:
        raise ValueError("Expected a higher-index strip and matching positive claddings")
    if not np.isfinite([level.zmin, level.thickness]).all() or level.thickness <= 0:
        raise ValueError("Expected a finite positive core thickness")

    logical = level.derived_layer or level.layer
    key = get_layer_tuple(logical.layer)
    if any((p.layer_info.layer, p.layer_info.datatype) != key for p in optical):
        raise ValueError("Port layers must match the core")
    # Reject other patterned layers rather than silently losing etches or slabs.
    shapes = component.get_polygons_points(by="tuple")
    if set(shapes) != {key} or len(shapes[key]) != 1:
        raise ValueError("Expected one polygon on the core layer only")
    x0, y = left.center
    x1 = right.center[0]
    w0, w1 = left.width, right.width
    polygon = Polygon(shapes[key][0])
    expected = Polygon([(x0, y-w0/2), (x0, y+w0/2), (x1, y+w1/2), (x1, y-w1/2)])
    if x1 <= x0 or not polygon.is_valid or polygon.symmetric_difference(expected).area > 1e-10 * expected.area:
        raise ValueError("Core polygon must match a straight or linear taper between port planes")

    if w0 == w1:
        sections = ((w0, x1-x0),)
    else:
        # Exact endpoint mode bases at zero propagation distance.
        midpoints = tuple((w0 + (w1-w0)*(i+0.5)/cells, (x1-x0)/cells) for i in range(cells))
        sections = ((w0, 0.0), *midpoints, (w1, 0.0))
    return Strip(names, (x0, x1), level.zmin, level.thickness, n, background, sections)


def named_s(dense, ports):
    """Convert a dense pair to SAX 0.18 (input, output) keys without JAX."""
    dense = np.asarray(dense)
    n = len(ports)
    if dense.shape != (n, n) or set(ports.values()) != set(range(n)):
        raise ValueError("Port map must index every row and column exactly once")
    return {(src, dst): dense[j, i] for src, i in ports.items() for dst, j in ports.items()}
