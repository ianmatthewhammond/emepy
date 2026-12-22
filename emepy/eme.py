"""Eigenmode expansion with optional distributed mode solves."""
from copy import copy
import warnings

import numpy as np

from emepy.fields import amplitudes, coefficients, fill
from emepy.network import repeat
from emepy.basis import ModeCache, key
from emepy.missing import groups, missing_light
from emepy.scattering import unmatched, flux_gram, flux_gain, propagation_gram, reference_admittance
from scipy.linalg import block_diag
from emepy.models import Layer, Model, ModelTools, InterfaceMultiMode, InterfaceSingleMode
from emepy.monitors import Monitor


def am_master(parallel=True):
    if parallel:
        try:
            from mpi4py import MPI
        except ImportError:
            return True
        return MPI.COMM_WORLD.Get_rank() == 0
    return True


class EME:
    def __init__(self, layers=None, num_periods=1, mesh_z=200, parallel=False, quiet=False,
                 *, mode_buffer=0, cache_size=8, method="dual", require_partner=False, tolerance=0.01):
        """Stack of layers, optionally repeated.

        method picks how junctions treat light that the retained modes cannot
        carry. "dual" (default) returns it to the retained modes and tends to
        overestimate transmission. "admittance" absorbs it and tends to
        underestimate transmission.

        After each solve, missing_light estimates the power fraction that the
        retained modes cannot carry, for light entering in each port of the S
        matrix. A warning is raised above tolerance.
        method_difference is the largest difference in port power between the
        two methods. It shrinks when a device is cut into more slices, even if
        both answers are wrong, so it is not a convergence test. Set
        tolerance=None to skip both.
        """
        self.num_periods = num_periods
        self.mesh_z = mesh_z
        self.quiet = quiet
        if not isinstance(mode_buffer, (int, np.integer)) or mode_buffer < 0 or cache_size < 0:
            raise ValueError("Expected nonnegative mode buffer and cache size")
        self.mode_buffer = mode_buffer
        self.cache = ModeCache(cache_size)
        self.method = method
        self.require_partner = require_partner
        self.tolerance = tolerance
        self.reset(parallel=parallel)
        self.layers = list(layers or [])

    def reset(self, full_reset=True, parallel=False, configure_parallel=True):
        if full_reset:
            if parallel:
                from mpi4py import MPI
                self.comm = MPI.COMM_WORLD
            self.parallel = parallel
            self.layers = []
            self.cache.entries.clear()
        self.size = self.comm.Get_size() if self.parallel else 1
        self.monitors = []
        self.custom_monitors = []
        self._invalidate()

    def _invalidate(self):
        self.network = None
        self.networks = {}
        self.full_network = None
        self.parts = []
        self.field_passes = 0
        self.return_join = None
        self.join_count = 0
        self.flux_gain = self.propagation_gain = None
        self.missing_light = self.method_difference = None
        self.activated_layers = {}
        self.state = 0
        self.signature = None
        self.diagnostics = []

    def am_master(self):
        return am_master(self.parallel)

    def add_layer(self, layer):
        self.layers.append(layer)
        self._invalidate()

    def add_layers(self, *layers):
        for layer in layers:
            self.add_layer(layer)

    def _get_total_length(self):
        return sum(l.length for l in self.layers)

    def solve_modes(self):
        self._invalidate()
        if not self.layers or self.num_periods < 1:
            raise ValueError("Need at least one layer and one period")
        self.wavelength = self.layers[0].wavelength
        if not isinstance(self.num_periods, (int, np.integer)) or self.wavelength <= 0 or not np.isfinite(self.wavelength):
            raise ValueError("Use integer periods and a positive wavelength")
        if any(layer.wavelength != self.wavelength for layer in self.layers):
            raise ValueError("Use one wavelength for all layers")
        if self.size == 1:
            self.activated_layers[0] = [self.cache.activate(layer, self.mode_buffer) for layer in self.layers]
        else:
            local = {}
            error = None
            try:
                for i in range(self.comm.Get_rank(), len(self.layers), self.size):
                    local[i] = self.cache.activate(self.layers[i], self.mode_buffer)
            except Exception as exc:
                error = str(exc)
            errors = self.comm.allgather(error)
            if any(e is not None for e in errors):
                raise RuntimeError(f"Distributed mode solve failed {errors}")
            all_layers = {i: a for group in self.comm.allgather(local) for i, a in group.items()}
            self.activated_layers[0] = [all_layers[i] for i in range(len(self.layers))]
        if self.mode_buffer:
            for active in (self.activated_layers[0][0], self.activated_layers[0][-1]):
                neff = np.array([m.neff for m in active.modes])
                k = len(neff)-self.mode_buffer
                if np.min(abs(neff[:k,None]-neff[None,k:])) < 1e-6:
                    raise ValueError("Port cut splits a degenerate cluster. Request the full cluster")
        self.state = 2

    def _requested(self, section):
        """Modes before the buffer, plus any that equal the last of them."""
        modes, count = section.modes, section.num_modes - self.mode_buffer
        while count < len(modes) and abs(modes[count].neff - modes[count-1].neff) < 1e-6:
            count += 1
        return modes[:count]

    def _join(self, left, right):
        cls = InterfaceSingleMode if left.num_modes == right.num_modes == 1 else InterfaceMultiMode
        options = {}
        if self.mode_buffer and self.method == "admittance":
            options["admittance"] = reference_admittance(self._requested(left), self._requested(right))
        interface = cls(left, right, method=self.method, **options)
        d = interface.diagnostics
        d["unmatched"] = unmatched(d["overlap"], left.modes, right.modes,
                                   (left.num_modes-self.mode_buffer, right.num_modes-self.mode_buffer))
        self.diagnostics.append(d)
        if self.require_partner and d["unmatched"]:
            raise ValueError(f"Missing modal partners {d['unmatched']}. Increase mode_buffer and check convergence")
        return interface

    def _cell_parts(self):
        sections = self.activated_layers[0]
        parts = [sections[0]]
        for left, right in zip(sections, sections[1:]):
            parts.extend((self._join(left, right), right))
        return parts

    def propagate_layers(self):
        parts = self._cell_parts()
        self.parts = parts
        self.networks[0] = ModelTools._prop_all(*parts)
        self.state = 4

    def build_network(self):
        cell = self.networks[0]
        self.period_products = 0
        result = cell
        if self.num_periods > 1:
            self.return_join = self._join(self.parts[-1], self.parts[0])
            s, self.period_products = repeat(cell, self.return_join, self.num_periods)
            result = Model(s, cell.left_ports, self.wavelength)
        self.full_network = result
        self.join_count = len(self.layers) * self.num_periods - 1
        if self.mode_buffer:
            nl, nr = self.layers[0].num_modes, self.layers[-1].num_modes
            keep = np.r_[:nl, result.left_ports:result.left_ports+nr]
            result = Model(result.s_params[0][np.ix_(keep, keep)], nl, self.wavelength)
        self.network = result
        left = self.parts[0].modes[:result.left_ports]
        right = self.parts[-1].modes[:result.right_ports]
        gl, gr = flux_gram(left), flux_gram(right)
        self.flux_gram = block_diag(gl,gr)
        self.propagation_gram = block_diag(propagation_gram(gl,left), propagation_gram(gr,right))
        self.flux_gain = flux_gain(result.s_params[0], self.flux_gram)
        self.propagation_gain = flux_gain(result.s_params[0], self.propagation_gram)
        if self.flux_gain > 1.001 or self.propagation_gain > 1.001:
            warnings.warn(
                f"Coherent power gain exceeds tolerance (sampled {self.flux_gain:.6g}, "
                f"model {self.propagation_gain:.6g}). Refine the grid and basis before using this S matrix.",
                RuntimeWarning, stacklevel=2,
            )
        self._estimate_missing_light()
        self.signature = self._signature()
        self.state = 6

    def _estimate_missing_light(self):
        self.missing_light = self.method_difference = None
        if self.tolerance is None:
            return
        self.missing_light = missing_light(
            self.parts[::2], self.num_periods, (self.network.left_ports, self.network.right_ports))
        self.method_difference = self._compare_methods()
        names = self.network.left_pins + self.network.right_pins
        poor = {n: v for n, v in zip(names, self.missing_light) if v > self.tolerance}
        if poor:
            shares = ", ".join(f"{v:.1%} from {n}" for n, v in poor.items())
            warnings.warn(
                f"Power may leave the retained modes, about {shares}. "
                "Compare with more modes or a full-vector solver before relying on this result.",
                RuntimeWarning, stacklevel=4,
            )

    def _compare_methods(self):
        """Repeat the assembly with the other treatment of missing modes."""
        other = copy(self)
        other.method = "admittance" if self.method == "dual" else "dual"
        other.tolerance, other.require_partner = None, False
        other.networks, other.diagnostics = {}, []
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                other.propagate_layers()
                other.build_network()
        except (ValueError, np.linalg.LinAlgError):
            return None
        # Within a group of equal modes only the singular values are physical.
        nl = self.network.left_ports
        ports = groups(self.parts[0].modes[:nl])
        ports += [[nl + i for i in g] for g in groups(self.parts[-1].modes[:self.network.right_ports])]
        a, b = (e.network.s_params[0] for e in (self, other))
        return float(max(
            np.max(abs(np.linalg.svd(a[np.ix_(p, q)], compute_uv=False)**2
                       - np.linalg.svd(b[np.ix_(p, q)], compute_uv=False)**2))
            for p in ports for q in ports
        ))

    def propagate(self, left_coeffs=None, right_coeffs=None):
        self.solve_modes()
        self.propagate_layers()
        self.build_network()
        if self.monitors or self.custom_monitors:
            self.field_propagate(left_coeffs, right_coeffs)
        self.state = 8
        return self.network

    def _signature(self):
        signature = (self.num_periods, self.mode_buffer, self.method, self.require_partner, self.tolerance, tuple(
            (l.length, l.wavelength, l.num_modes, key(l.mode_solver, l.num_modes + self.mode_buffer))
            for l in self.layers))
        return None if any(k[-1] is None for k in signature[-1]) else signature

    def s_parameters(self, freqs=None):
        if self.network is None or self.signature is None or self.signature != self._signature():
            self.solve_modes()
            self.propagate_layers()
            self.build_network()
        return self.network.s_parameters(freqs)

    def network_gradient(self, source=0, target=None):
        """Return ``|S[target,source]|²`` with its derivatives for every layer length."""
        from .adjoint import network_gradient

        return network_gradient(self, source, target)

    def to_sax(self):
        """SAX component at one wavelength. Its lengths argument can be differentiated with JAX."""
        from .autodiff import length_model

        return length_model(self)

    def to_simphony(self):
        """Simphony component at one wavelength, with ports left0, right0 and so on."""
        self.s_parameters()
        return self.network.to_simphony()

    def classical_sim(self):
        """Create a Simphony ClassicalSim ready for lasers and detectors."""
        from simphony.classical import ClassicalSim

        return ClassicalSim(ckt=self.to_simphony(), wl=[self.layers[0].wavelength])

    def get_sources(self):
        length = self._get_total_length()
        sources = {0: []}
        for monitor in self.monitors + self.custom_monitors:
            for source in monitor.sources:
                period = min(int(source.z / length), self.num_periods-1) if length else 0
                group = sources.setdefault(period, [])
                if source not in group:
                    group.append(source)
        return sources

    def add_monitor(self, axes="xz", sources=None, mesh_z=None, z_range=None, location=None,
                    components=None, exempt=True, *, grid_z=None):
        """Register a plane or volume. Coordinates and locations are in micrometers."""
        axes = "".join(sorted(axes))
        if axes not in ("xy", "xz", "yz", "xyz"):
            raise ValueError("Use xy, xz, yz or xyz")
        if not self.layers:
            raise ValueError("Add layers before registering monitors")
        solver = self.layers[0].mode_solver
        x, y = np.asarray(solver.after_x), np.asarray(solver.after_y)
        total = self._get_total_length() * self.num_periods
        if axes == "xy":
            grid_z = [0. if location is None else location]
            location = grid_z[0]
        elif grid_z is None:
            count = self.mesh_z if mesh_z is None else mesh_z
            grid_z = np.linspace(0, total, count*self.num_periods, endpoint=False)
        z = np.asarray(grid_z, dtype=float)
        if z_range is not None:
            z = z[(z >= z_range[0]-1e-13) & (z <= z_range[1]+1e-13)]
        if (z.ndim != 1 or not len(z) or not np.isfinite(z).all() or z.min() < 0
                or z.max() > total+1e-12 or np.any(np.diff(z) <= 0)):
            raise ValueError("Need increasing monitor positions within the device")
        available = ["Ex", "Ey", "Ez", "Hx", "Hy", "Hz", "n"]
        components = available if components is None else list(components)
        if not components or not set(components).issubset(available):
            raise ValueError(f"Select components from {available}")
        shape = dict(x=len(x), y=len(y), z=len(z))
        dimensions = (len(components), *(shape[axis] for axis in axes))
        monitor = Monitor(axes, dimensions, components, z_range, x, y, z, location,
                          sources=list(sources or []), total_length=total)
        self.monitors.append(monitor)
        return monitor

    def field_propagate(self, left_coeffs=None, right_coeffs=None):
        """Each distinct excitation gets one suffix sweep and one forward pass."""
        computed = {}
        self.field_passes = 0
        for monitor in self.monitors + self.custom_monitors:
            if not np.isclose(monitor.total_length, self._get_total_length()*self.num_periods):
                raise ValueError("Device length changed. Recreate monitors after reset(False)")
            left = left_coeffs
            if left is None:
                left = [] if monitor.sources or (right_coeffs is not None and len(right_coeffs)) else [1]
            l = coefficients(left, self.network.left_ports)
            r = coefficients(right_coeffs, self.network.right_ports)
            monitor.left_source, monitor.right_source = bool(np.any(l)), bool(np.any(r))
            tag = tuple((src.z, src.k, tuple(src.mode_coeffs)) for src in monitor.sources)
            tag = (tag, l.tobytes(), r.tobytes())
            if tag not in computed:
                computed[tag] = amplitudes(self, monitor.sources,
                                           coefficients(l,self.full_network.left_ports),
                                           coefficients(r,self.full_network.right_ports))
                self.field_passes += 1
            fill(monitor, computed[tag])

    def draw(self, z_range=None, mesh_z=200, plot_sources=True, plot_xy_sources=True):
        """Draw the sampled index without solving for modes."""
        sources = [s for group in self.get_sources().values() for s in group] if plot_sources else []
        mon = self.add_monitor("xz", components=["n"], z_range=z_range, mesh_z=mesh_z, sources=sources)
        self.monitors.pop()
        if plot_xy_sources:
            mon.xy_monitors = [m for m in self.monitors if m.axes == "xy"]
        boundaries = np.cumsum([l.length for l in self.layers]*self.num_periods)
        for i, z in enumerate(mon.grid_z):
            j = np.searchsorted(boundaries, z, side="right") % len(self.layers)
            n = self.layers[j].mode_solver.n
            mon.field[0,:,i] = n[:, len(mon.grid_y)//2]
        return mon.visualize(component="n", show_xy_monitors=plot_xy_sources)
