"""Serial eigenmode expansion."""
import numpy as np

from emepy.models import ModelTools, InterfaceMultiMode, InterfaceSingleMode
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
    def __init__(self, layers=None, num_periods=1, mesh_z=200, parallel=False, quiet=False, **kwargs):
        self.num_periods = num_periods
        self.mesh_z = mesh_z
        self.quiet = quiet
        self.reset(parallel=parallel)
        self.layers = list(layers or [])

    def reset(self, full_reset=True, parallel=False, configure_parallel=True):
        if full_reset:
            self.parallel = parallel
            self.layers = []
        self.size = 1
        self.monitors = []
        self.custom_monitors = []
        self._invalidate()

    def _invalidate(self):
        self.network = None
        self.networks = {}
        self.activated_layers = {}
        self.state = 0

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
        self.activated_layers[0] = [layer.activate_layer()[0][0] for layer in self.layers]
        self.state = 2

    @staticmethod
    def _join(left, right):
        cls = InterfaceSingleMode if left.num_modes == right.num_modes == 1 else InterfaceMultiMode
        return cls(left, right)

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
        self.network = result
        self.state = 6

    def propagate(self, left_coeffs=None, right_coeffs=None):
        self.solve_modes()
        self.propagate_layers()
        self.build_network()
        if self.monitors or self.custom_monitors:
            self.field_propagate(left_coeffs, right_coeffs)
        self.state = 8
        return self.network

    def s_parameters(self, freqs=None):
        if self.network is None:
            self.propagate()
        return self.network.s_parameters(freqs)
