"""Curves for waveguides that bend, given as points or read from their outline."""

from dataclasses import dataclass

import numpy as np

# Weight against changes in slope of the curvature. Higher values follow sudden
# changes less, lower ones follow the steps of the drawing grid.
SMOOTH = 200.0


@dataclass(frozen=True, eq=False)
class Curve:
    """A path with its heading and curvature at many positions along its length."""

    s: np.ndarray
    points: np.ndarray
    heading: np.ndarray
    grain: float = 1e-6  # smallest meaningful step in curvature

    @property
    def length(self):
        return float(self.s[-1])

    def at(self, s):
        """Point and heading at one position."""
        point = [np.interp(s, self.s, self.points[:, i]) for i in (0, 1)]
        return np.array(point), float(np.interp(s, self.s, self.heading))

    def curvature(self, a, b):
        """Mean curvature between two positions. Positive turns left."""
        value = (np.interp(b, self.s, self.heading) - np.interp(a, self.s, self.heading)) / (b - a)
        return float(round(self.grain * round(value / self.grain), 9))

    def jumps(self, least=0.01):
        """Positions where the curvature changes abruptly, such as the ends of an arc."""
        middle = (self.s[1:] + self.s[:-1]) / 2
        k = np.diff(self.heading) / np.diff(self.s)
        step = np.diff(k)
        # An Euler bend changes a little at every point, an arc once.
        usual = np.convolve(abs(step), np.ones(9) / 9, mode="same") if len(step) > 9 else abs(step)
        found = np.flatnonzero((abs(step) > least) & (abs(step) > 3 * usual))
        return [float(self.s[i + 1]) for i in found if 0 < self.s[i + 1] < self.length and middle[i] >= 0]


def from_points(points, start, end):
    """A smooth curve through points on a path. start and end are headings in radians."""
    points = np.asarray(points, float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("A path is a list of two or more finite (x, y) points")
    step = np.diff(points, axis=0)
    keep = np.r_[True, np.hypot(*step.T) > 1e-9]
    points = points[keep]
    step = np.diff(points, axis=0)
    chord = np.unwrap(np.arctan2(step[:, 1], step[:, 0]))
    chord += 2 * np.pi * np.round((start - chord[0]) / (2 * np.pi))
    end += 2 * np.pi * np.round((chord[-1] - end) / (2 * np.pi))
    size = np.hypot(*step.T)
    # Each chord has the heading of the arc's middle. Weight neighbors by length.
    inner = (chord[:-1] * size[1:] + chord[1:] * size[:-1]) / (size[:-1] + size[1:])
    heading = np.r_[start, inner, end]
    turn = np.diff(heading)
    if np.max(abs(turn)) > np.radians(20):
        raise ValueError("The path has a corner or too few points. Neighboring points may turn by 20 degrees at most")
    arcs = size / np.sinc(turn / (2 * np.pi))
    return Curve(np.r_[0.0, np.cumsum(arcs)], points, heading)


def trace(outline, start, end, width, *, step=0.05, knot=0.25):
    """Middle of a waveguide between two ports, as ((x, y), heading) pointing along the path.

    The outline is on a grid of about 1 nm, whose steps would look like large
    curvature. A smooth curve is therefore fitted through the middle points.
    """
    import shapely

    (here, heading), (goal, last) = start, end
    here, goal = np.asarray(here, float), np.asarray(goal, float)
    found, angles = [here], [heading]
    limit = 20 * (np.hypot(*(goal - here)) + np.sqrt(outline.area))
    shapely.prepare(outline)
    while np.hypot(*(goal - here)) > 1.5 * step:
        ahead = here + step * np.array([np.cos(heading), np.sin(heading)])
        normal = np.array([-np.sin(heading), np.cos(heading)])
        cut = outline.intersection(shapely.LineString([ahead - width * normal, ahead + width * normal]))
        parts = [np.sort((shapely.get_coordinates(p) - ahead) @ normal) for p in getattr(cut, "geoms", [cut])
                 if not p.is_empty and p.length > 1e-6]
        parts = [p for p in parts if p[0] <= 0.25 * width and p[-1] >= -0.25 * width]
        if not parts or len(found) * step > limit:
            raise ValueError("Could not follow the waveguide between its ports. Pass its path, for example "
                             "path=gf.path.euler(...)")
        middle = min(((p[0] + p[-1]) / 2 for p in parts), key=abs)
        new = ahead + middle * normal
        turn = np.arctan2(*(new - here)[::-1]) - heading
        turn = (turn + np.pi) % (2 * np.pi) - np.pi
        # Follow slowly, so that the drawing grid does not steer the search.
        heading += 0.3 * turn + (0.1 * (angles[-1] - angles[-6]) if len(angles) > 6 else 0.0)
        here = new
        found.append(here)
        angles.append(heading)
    found = np.array([*found, goal])
    return _fit(found, start[1], last, knot)


def _fit(points, start, end, knot):
    from scipy.optimize import least_squares

    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    chord = np.unwrap(np.arctan2(*np.diff(points, axis=0).T[::-1]))
    turned = start + chord[-1] - chord[0]
    end = end + 2 * np.pi * np.round((turned - end) / (2 * np.pi))
    count = max(4, int(np.ceil(s[-1] / knot)) + 1)
    knots = np.linspace(0, 1, count)
    fine = np.linspace(0, 1, 8 * (count - 1) + 1)
    at = s / s[-1]

    def curve(p):
        length, k = p[0], p[1:]
        kf = np.interp(fine, knots, k)
        ds = length * (fine[1] - fine[0])
        heading = start + np.r_[0.0, np.cumsum((kf[1:] + kf[:-1]) / 2 * ds)]
        middle = (heading[1:] + heading[:-1]) / 2
        xy = points[0] + np.r_[np.zeros((1, 2)), np.cumsum(ds * np.c_[np.cos(middle), np.sin(middle)], axis=0)]
        return heading, xy

    def residual(p):
        heading, xy = curve(p)
        off = np.c_[np.interp(at, fine, xy[:, 0]), np.interp(at, fine, xy[:, 1])] - points
        # Only the distance across the path counts, not the position along it.
        h = np.interp(at, fine, heading)
        across = off[:, 1] * np.cos(h) - off[:, 0] * np.sin(h)
        grid = 3e-4
        rough = np.diff(p[1:], 2) * SMOOTH
        ends = np.r_[xy[-1] - points[-1], (heading[-1] - end) * 0.1] / grid
        return np.r_[across / grid, rough, ends]

    guess = np.r_[s[-1], np.full(count, (end - start) / s[-1])]
    solved = least_squares(residual, guess, x_scale=np.r_[1.0, np.full(count, 0.1)], method="trf")
    heading, xy = curve(solved.x)
    # A curvature read from the outline is known to about 0.003 per micrometer.
    return Curve(solved.x[0] * fine, xy, heading, grain=0.005)

