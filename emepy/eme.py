"""Serial eigenmode expansion."""
import numpy as np

from emepy.basis import ModeCache, key
from emepy.scattering import unmatched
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
                 *, mode_buffer=0, cache_size=8, method="admittance", require_partner=False):
        self.num_periods = num_periods
        self.mesh_z = mesh_z
        self.quiet = quiet
        if not isinstance(mode_buffer, (int, np.integer)) or mode_buffer < 0 or cache_size < 0:
            raise ValueError("Expected nonnegative mode buffer and cache size")
        self.mode_buffer = mode_buffer
        self.cache = ModeCache(cache_size)
        self.method = method
        self.require_partner = require_partner
        self.reset(parallel=parallel)
        self.layers = list(layers or [])

    def reset(self, full_reset=True, parallel=False, configure_parallel=True):
        if full_reset:
            self.parallel = parallel
            self.layers = []
            self.cache.entries.clear()
        self.size = 1
        self.monitors = []
        self.custom_monitors = []
        self._invalidate()

    def _invalidate(self):
        self.network = None
        self.networks = {}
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
        self.activated_layers[0] = [self.cache.activate(layer, self.mode_buffer) for layer in self.layers]
        self.state = 2

    def _join(self, left, right):
        cls = InterfaceSingleMode if left.num_modes == right.num_modes == 1 else InterfaceMultiMode
        interface = cls(left, right, method=self.method)
        d = interface.diagnostics
        d["unmatched"] = unmatched(d["overlap"], left.modes, right.modes,
                                   (left.num_modes-self.mode_buffer, right.num_modes-self.mode_buffer))
        self.diagnostics.append(d)
        if self.require_partner and d["unmatched"]:
            raise ValueError(f"Missing modal partners {d['unmatched']}. Increase mode_buffer and check convergence")
        return interface

    def propagate_layers(self):
        sections = self.activated_layers[0]
        parts = [sections[0]]
        for left, right in zip(sections, sections[1:]):
            parts.extend((self._join(left, right), right))
        self.parts = parts
        self.networks[0] = ModelTools._prop_all(*parts)
        self.state = 4

    def build_network(self):
        cell = self.networks[0]
        result = cell
        if self.num_periods > 1:
            self.return_join = self._join(self.parts[-1], self.parts[0])
            for _ in range(1, self.num_periods):
                result = ModelTools._prop_all(result, self.return_join, cell)
        self.full_network = result
        self.join_count = len(self.layers) * self.num_periods - 1
        if self.mode_buffer:
            nl, nr = self.layers[0].num_modes, self.layers[-1].num_modes
            keep = np.r_[:nl, result.left_ports:result.left_ports+nr]
            result = Model(result.s_params[0][np.ix_(keep, keep)], nl, self.wavelength)
        self.network = result
        self.signature = self._signature()
        self.state = 6

    def propagate(self, left_coeffs=None, right_coeffs=None):
        self.solve_modes()
        self.propagate_layers()
        self.build_network()
        if self.monitors or self.custom_monitors:
            self.field_propagate(left_coeffs, right_coeffs)
        self.state = 8
        return self.network

    def _signature(self):
        return (self.num_periods, self.mode_buffer, self.method, self.require_partner, tuple(
            (id(l.mode_solver), l.length, l.wavelength, l.num_modes, key(l.mode_solver, l.num_modes + self.mode_buffer))
            for l in self.layers))

    def s_parameters(self, freqs=None):
        if self.network is None or self.signature != self._signature():
            self.propagate()
        return self.network.s_parameters(freqs)
