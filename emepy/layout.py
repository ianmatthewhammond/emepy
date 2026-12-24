"""Turn a gdsfactory component into an EMEPy device.

The layout x axis becomes the propagation direction, layout y becomes the
transverse x axis, and the layer stack height becomes y. A bend is cut across
its own middle line instead. gdsfactory is only imported when a component is
read.
"""

from dataclasses import dataclass, replace
from functools import cached_property
import warnings

import numpy as np

from .centerline import Curve, from_points, trace
from .device import Device, Port, Result, _Frame, _vector_run
from .sections import Block, CrossSection


COARSE = 5  # harmonics per µm at which slices are chosen


@dataclass(frozen=True)
class Level:
    """A drawn layer extruded to one material. geometry is a shapely shape."""

    name: str
    geometry: object
    zmin: float
    zmax: float
    index: float
    order: int
    sidewall_angle: float = 0.0
    width_to_z: float = 0.0

    @cached_property
    def _tree(self):
        import shapely

        return shapely.STRtree(getattr(self.geometry, "geoms", [self.geometry]))

    def cut(self, line):
        """Parts of a line inside the layer. A layer of vias can hold thousands of shapes."""
        found = [self._tree.geometries[i].intersection(line) for i in self._tree.query(line)]
        return [part for piece in found for part in getattr(piece, "geoms", [piece])
                if not part.is_empty and part.length > 1e-6]


@dataclass(frozen=True)
class Layout:
    """Everything needed to cut a component into cross-sections at any spacing."""

    levels: tuple
    cladding: tuple  # blocks without lateral limits, drawn first
    background: float
    ports: tuple  # (name, side, y, width)
    span: tuple  # start and end along the layout x axis
    wavelength: float
    sidewall_steps: int = 3
    port_modes: int = 1
    curve: Curve | None = None  # the path of a bend. x is then the length along it

    def section(self, x, *, only=None):
        """Cross-section at x, or the waveguide around one lateral position."""
        import shapely

        blocks = list(self.cladding)
        if self.curve is None:
            reach = 1e6
            origin, across = np.array([x, 0.0]), np.array([0.0, 1.0])
        else:
            # Farther out the line can meet another part of the same bend.
            reach = 3.0
            origin, heading = self.curve.at(x)
            across = np.array([-np.sin(heading), np.cos(heading)])
        line = shapely.LineString([origin - reach * across, origin + reach * across])
        for level in sorted(self.levels, key=lambda v: -v.order):
            spans = [
                tuple(np.sort((shapely.get_coordinates(part)[[0, -1]] - origin) @ across).tolist())
                for part in level.cut(line)
            ]
            for lo, hi in sorted(spans):
                if only is not None and not lo - 1e-3 <= only <= hi + 1e-3:
                    continue
                if self.curve is not None:
                    # The drawing grid moves both walls by about 1 nm from slice
                    # to slice. Equal sections are solved only once.
                    middle, width = 0.002 * round((lo + hi) / 0.004), round(hi - lo, 3)
                    lo, hi = middle - width / 2, middle + width / 2
                blocks.extend(self._extrude(level, round(lo, 6), round(hi, 6), reach))
        return CrossSection(tuple(blocks), self.background)

    def _extrude(self, level, lo, hi, reach):
        tilt = np.tan(np.radians(level.sidewall_angle))
        steps = self.sidewall_steps if tilt else 1
        edges = np.linspace(level.zmin, level.zmax, steps + 1)
        reference = level.zmin + level.width_to_z * (level.zmax - level.zmin)
        for z0, z1 in zip(edges, edges[1:]):
            inset = tilt * ((z0 + z1) / 2 - reference)
            if hi - lo > 2 * inset + 1e-6:
                # A layer that leaves the cut line has no edge there.
                span = (None if lo < 1e-3 - reach else lo + inset, None if hi > reach - 1e-3 else hi - inset)
                yield Block(span, (float(z0), float(z1)), level.index)

    def _cuts(self):
        """Positions where the outline jumps, turns or reverses, which must fall between slices.

        Without the last two, a hole or tooth shorter than a slice could be
        missed at every slice length that is tried.
        """
        jumps = set()
        for level in self.levels:
            for polygon in getattr(level.geometry, "geoms", [level.geometry]):
                for ring in (polygon.exterior, *polygon.interiors):
                    p = np.asarray(ring.coords)
                    flat = (abs(np.diff(p[:, 0])) < 1e-6) & (abs(np.diff(p[:, 1])) > 1e-3)
                    if self.curve is None:
                        jumps.update(np.round(p[:-1][flat, 0], 6).tolist())
                    # Ignore steps of the drawing grid.
                    q = np.asarray(ring.simplify(0.005).coords)[:-1]
                    before, after = q - np.roll(q, 1, axis=0), np.roll(q, -1, axis=0) - q
                    turn = np.arctan2(before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0],
                                      np.sum(before * after, axis=1))
                    corner = abs(turn) > np.radians(15)
                    if self.curve is None:
                        corner |= np.any(before * after < 0, axis=1)
                    jumps.update(np.round(self._along(q[corner]), 6).tolist())
        if self.curve is not None:
            jumps.update(np.round(self.curve.jumps(), 6).tolist())
        start, end = self.span
        return [start, *sorted(v for v in jumps if start + 1e-6 < v < end - 1e-6), end]

    def _along(self, points):
        """Position of points along the layout."""
        if self.curve is None:
            return points[:, 0]
        distance = np.hypot(*(points[:, None] - self.curve.points).transpose(2, 0, 1))
        return self.curve.s[np.argmin(distance, axis=1)] if len(points) else np.zeros(0)

    def _stepped(self):
        """Whether all edges run along or across x, so that slices are exact."""
        import shapely

        if self.curve is not None:
            return False
        for level in self.levels:
            for polygon in getattr(level.geometry, "geoms", [level.geometry]):
                for ring in (polygon.exterior, *polygon.interiors):
                    step = abs(np.diff(shapely.get_coordinates(ring), axis=0))
                    if np.any(np.min(step, axis=1) > 1e-6):
                        return False
        return True

    def device(self, slice_length=0.5):
        """Cut into uniform sections no longer than slice_length."""
        if not slice_length > 0:
            raise ValueError("slice_length must be positive")
        sections, lengths = [], []
        cuts = self._cuts()
        for a, b in zip(cuts, cuts[1:]):
            count = int(np.ceil((b - a) / slice_length - 1e-9))
            for i in range(count):
                section = self.section(a + (b - a) * (i + 0.5) / count)
                if self.curve is not None:
                    left, right = (a + (b - a) * (i + v) / count for v in (0, 1))
                    section = section.bent(self.curve.curvature(left, right), axis=0.0)
                if sections and sections[-1] == section:
                    lengths[-1] += (b - a) / count
                else:
                    sections.append(section)
                    lengths.append((b - a) / count)
        start, end = self.span
        # A cut across a bend is never quite parallel to the end of the guide.
        nudge = 1e-4 if self.curve is None else 0.01
        leads = [self.section(start + nudge), self.section(end - nudge)]
        ports = [
            Port(name, side, self.section(start + nudge if side == "left" else end - nudge, only=y), self.port_modes)
            for name, side, y, _ in self.ports
        ]
        return Device([leads[0], *sections, leads[1]], lengths, self.wavelength, ports)

    def solve(self, method="vector", *, tolerance=0.01, slice_length=0.5, min_slice=0.05, excitation=None,
              **options):
        """Solve, then halve the slices until the port powers settle as well.

        excitation is that of Device.solve. The default is "te0" for one mode
        per port. With several port_modes it is "all", because "te0" would skip
        some of them and renumber the rest.
        """
        if method == "vector":
            options["excitation"] = excitation or ("te0" if self.port_modes == 1 else "all")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result = None
            if method == "vector" and not self._stepped() and options.get("densities") is None:
                result = self._sliced_first(tolerance, slice_length, min_slice, options)
            if result is None:
                result = self._sliced_last(method, tolerance, slice_length, min_slice, options)
        if not result.within_tolerance:
            warnings.warn(
                f"Port powers are uncertain by about {result.uncertainty:.2g}, above the tolerance of "
                f"{tolerance:.2g}. See Result.history.",
                RuntimeWarning, stacklevel=2,
            )
        return result

    def _sliced_first(self, tolerance, slice_length, min_slice, options):
        """Choose the slices at a coarse resolution, then solve that device. None if they do not settle.

        In twelve comparisons on tapers and S-bends, halving the slices had at
        most 1.35 times the effect plus 0.0025 at a fine resolution. The error
        is 4/3 of that before halving and 1/3 after it. The longer slices are
        used if they are good enough by this estimate.
        """
        powers, last, change, history = None, None, None, []
        try:
            while change is None or change > tolerance:
                if slice_length < min_slice * (1 - 1e-9):
                    return None
                device = self.device(slice_length)
                if device != last:
                    frame = _Frame.around(device, options.get("margin", 0.5))
                    before = powers
                    powers = abs(_vector_run(frame, frame.model(COARSE, options["excitation"]), follow=True).s) ** 2
                    history.append(dict(density=COARSE, slice_length=slice_length))
                    if before is not None:
                        change = history[-1]["change"] = float(np.max(abs(powers - before)))
                last, slice_length = device, slice_length / 2
        except ValueError:
            return None  # The leads or ports need a finer basis to guide at all.
        slice_length *= 2  # the last one tried
        if 1.8 * change + 0.0035 <= tolerance:
            change, slice_length = 1.8 * change + 0.0035, 2 * slice_length
        result = self.device(slice_length).solve(tolerance=tolerance, **options)
        result.history[-1]["slice_length"] = slice_length
        result.history = history + result.history
        result.uncertainty = max(result.uncertainty, change)
        return result

    def _sliced_last(self, method, tolerance, slice_length, min_slice, options):
        """Solve, then halve the slices at the same resolution until powers settle."""
        result = self.device(slice_length).solve(method, tolerance=tolerance, **options)
        result.history[-1]["slice_length"] = slice_length
        if method == "vector":
            last = [h for h in result.history if "size" in h][-1]
            options = dict(options, densities=(last["density"],), margin=last["margin"])
        else:
            options = dict(options, spacing=0.7 * options.get("spacing", 0.03), refine=False)
        base, settled = result.uncertainty, self._stepped()
        coarse = self.device(slice_length)
        while not settled and slice_length / 2 >= min_slice * (1 - 1e-9):
            slice_length /= 2
            fine = self.device(slice_length)
            if fine == coarse:
                continue
            finer = fine.solve(method, tolerance=tolerance, **options)
            change = float(np.max(abs(abs(finer.s) ** 2 - abs(result.s) ** 2)))
            note = dict(finer.history[-1], slice_length=slice_length, change=change)
            result = replace(finer, history=result.history + [note], uncertainty=max(base, change))
            coarse, settled = fine, change <= tolerance
        if not settled:
            result.uncertainty = max(result.uncertainty, 2 * tolerance)
            result.history[-1]["error"] = "Slices did not settle above min_slice"
        return result


def _index(material, wavelength, indices):
    """Index at one wavelength, from the caller first and then the active PDK."""
    source = (indices or {}).get(material)
    if source is None:
        import gdsfactory as gf

        known = getattr(gf.get_active_pdk(), "materials_index", None) or {}
        source = known.get(material)
        if source is None:
            raise ValueError(f"No refractive index for {material!r}. Pass indices={{{material!r}: value}}, or leave the layer out with ignore")
    value = complex(np.squeeze(source(wavelength) if callable(source) else source))
    if abs(value.imag) > 1e-6 * abs(value.real) or value.real <= 0:
        raise ValueError(f"{material!r} has index {value:.4g} at {wavelength} µm. Only lossless materials are supported")
    return value.real


def from_component(component, layer_stack=None, *, wavelength=1.55, indices=None, ports=None, port_modes=1,
                   sidewall_steps=3, ignore=(), clearance=0.8, path=None):
    """Read a component whose optical ports face west and east, or a single waveguide that bends.

    A component with two ports is followed along its middle if the ports do not
    lie on one straight line. path gives that line exactly, as a gdsfactory Path
    or a list of points from the first port to the second. Without it, the line
    is read from the outline, which smooths sudden changes in curvature over
    about half a micrometer.

    indices maps material names to an index or a function of wavelength, and
    overrides the active PDK. Drawn layers farther than clearance above or
    below the waveguide layers are left out, along with the names in ignore.
    port_modes is the number of modes reported for each port.
    """
    from gdsfactory.pdk import get_layer_stack, get_layer_tuple

    from gdsfactory.component import Component

    if not isinstance(component, Component):
        raise ValueError("Expected a gdsfactory Component. Place an all-angle component in one first")
    stack = get_layer_stack() if layer_stack is None else layer_stack
    optical = [p for p in component.ports if p.port_type == "optical" and (ports is None or p.name in ports)]
    turned = [p.name for p in optical if round(p.orientation) % 360 not in (0, 180)]
    bends = len(optical) == 2 and (path is not None or turned or _bent(*optical))
    if turned and not bends:
        raise ValueError(f"Ports {turned} do not face west or east. With more than two ports EME needs one "
                         "propagation axis. Solve bends as components of their own")
    if path is not None and not bends:
        raise ValueError("A path needs a component with two optical ports")
    if bends:
        sides = dict(left=optical[:1], right=optical[1:])
    else:
        sides = {side: [p for p in optical if round(p.orientation) % 360 == angle] for side, angle in
                 (("left", 180), ("right", 0))}
    if not all(sides.values()):
        raise ValueError("Need at least one optical port facing west and one facing east")
    span = [] if not bends else None
    for side, group in sides.items() if not bends else ():
        x = [p.center[0] for p in group]
        if max(x) - min(x) > 1e-3:
            raise ValueError(f"The {side} ports are not at the same x position")
        span.append(float(x[0]))
    if not bends and span[1] <= span[0]:
        raise ValueError("The west-facing ports must be left of the east-facing ports")

    everywhere = _wafer_layers()
    levels, claddings, skipped = [], [], []
    for name, level in stack.layers.items():
        if name in ignore:
            continue
        key = get_layer_tuple(_layer(level))
        zmin, zmax = sorted((level.zmin, level.zmin + level.thickness))
        if key in everywhere:
            claddings.append((level.mesh_order, zmin, zmax, level.material))
            continue
        # Evaluate the layer expression of this level alone. Several levels can
        # share one output layer, so merged output polygons would mix them.
        geometry = _polygons(level.layer.get_shapes(component), component.kcl.dbu)
        if geometry.is_empty or zmax <= zmin:
            continue
        if level.bias or level.z_to_bias:
            raise ValueError(f"Layer {name} has a bias, which is not supported")
        levels.append((name, geometry, zmin, zmax, level))
    if not levels:
        raise ValueError("The component has no polygons on the layers of this stack")

    port_keys = {(p.layer_info.layer, p.layer_info.datatype) for p in optical}
    guiding = [v for v in levels if get_layer_tuple(_layer(v[4])) in port_keys] or levels[:1]
    bottom, top = min(v[2] for v in guiding), max(v[3] for v in guiding)
    kept = []
    for name, geometry, zmin, zmax, level in levels:
        if zmin > top + clearance or zmax < bottom - clearance:
            skipped.append(name)
            continue
        kept.append(Level(name, geometry, zmin, zmax, _index(level.material, wavelength, indices),
                          level.mesh_order, level.sidewall_angle, level.width_to_z))

    regions = _claddings(claddings, bottom, top, clearance, lambda m: _index(m, wavelength, indices))
    background = max(index for *_, index in regions)
    blocks = [Block((None, None), (lo, hi), index) for lo, hi, index in regions if index != background]

    curve = None
    if bends:
        curve = _follow(guiding[0][1] if len(guiding) == 1 else _widest(guiding, optical), optical, path)
        span = [0.0, curve.length]
    found = tuple((p.name, side, 0.0 if bends else float(p.center[1]), float(p.width))
                  for side in ("left", "right") for p in sides[side])
    layout = Layout(tuple(kept), tuple(blocks), background, found, tuple(span), wavelength, sidewall_steps, port_modes,
                    curve)
    if skipped:
        warnings.warn(f"Left out layers far from the waveguide: {skipped}", stacklevel=2)
    return layout


def _bent(first, second):
    """Whether light has to turn on its way between two ports that face west or east."""
    if (round(first.orientation) - round(second.orientation)) % 360 != 180:
        return True
    if first.width != second.width:
        return False
    return abs(first.center[1] - second.center[1]) > 1e-3


def _widest(levels, ports):
    """The drawn layer that contains both ports."""
    import shapely

    ends = [shapely.Point(p.center) for p in ports]
    holding = [v[1] for v in levels if all(v[1].distance(e) < 2e-3 for e in ends)]
    if not holding:
        raise ValueError("No single layer connects the two ports")
    return min(holding, key=lambda g: g.area)


def _follow(outline, ports, path):
    first, second = ports
    start = np.radians(first.orientation + 180)
    start = np.arctan2(np.sin(start), np.cos(start))
    end = np.radians(second.orientation)
    if path is None:
        return trace(outline, (first.center, start), (second.center, end), max(first.width, second.width))
    points = np.asarray(getattr(path, "points", path), float)
    if np.hypot(*(points[0] - second.center)) < np.hypot(*(points[0] - first.center)):
        points = points[::-1]
    for point, port in ((points[0], first), (points[-1], second)):
        if np.hypot(*(point - port.center)) > 0.01:
            raise ValueError(f"The path must run from port to port. It misses {port.name} by "
                             f"{np.hypot(*(point - port.center)):.3g} µm")
    return from_points(points, start, end)


def _claddings(layers, bottom, top, clearance, index):
    """Uniform layers from clearance below the waveguide to clearance above it, as (low, high, index).

    Where wafer-wide layers overlap, the lowest mesh order wins. The outer two
    regions have no limit.
    """
    low, high = bottom - clearance, top + clearance
    cuts = sorted({low, high, *(z for _, *ends, _ in layers for z in ends if low < z < high)})
    regions = []
    for lo, hi in zip(cuts, cuts[1:]):
        if hi - lo < 1e-6:
            continue
        middle = (lo + hi) / 2
        here = [v for v in layers if v[1] <= middle <= v[2]]
        if here:
            value = index(min(here, key=lambda v: v[0])[3])
        elif lo < top:
            raise ValueError(f"The stack needs wafer-wide layers below and around the waveguide. "
                             f"Nothing fills {lo:g} to {hi:g} µm")
        else:
            warnings.warn(f"The stack has nothing above {lo:g} µm. Using air there", stacklevel=3)
            value = 1.0
        if regions and regions[-1][2] == value:
            regions[-1][1] = hi
        else:
            regions.append([lo, hi, value])
    regions[0][0] = regions[-1][1] = None
    return regions


def _polygons(region, dbu):
    """Merged shapes of a KLayout region in µm, with holes."""
    import shapely

    shapes = []
    for polygon in region.each_merged():
        hull = [(p.x * dbu, p.y * dbu) for p in polygon.each_point_hull()]
        holes = [[(p.x * dbu, p.y * dbu) for p in polygon.each_point_hole(i)] for i in range(polygon.holes())]
        shapes.append(shapely.Polygon(hull, holes))
    return shapely.union_all(shapes)


def _layer(level):
    logical = level.derived_layer or level.layer
    return getattr(logical, "layer", logical)


def _wafer_layers():
    import gdsfactory as gf

    try:
        return {tuple(gf.get_layer_tuple("WAFER"))}
    except Exception:
        return set()


def sdict(results, *, multimode=False):
    """Combine results at several wavelengths into a SAX dictionary.

    Keys are (input, output). With one mode per port the names have no suffix,
    unless multimode=True.
    """
    results = [results] if isinstance(results, Result) else list(results)
    ports = results[0].ports
    if any(r.ports != ports for r in results):
        raise ValueError("All results need the same ports")
    single = all(p.endswith("@0") for p in ports)
    names = [p if multimode or not single else p.removesuffix("@0") for p in ports]
    s = np.stack([r.s for r in results])
    s = s[0] if len(results) == 1 else np.moveaxis(s, 0, -1)
    return {(a, b): s[j, i] for i, a in enumerate(names) for j, b in enumerate(names)}
