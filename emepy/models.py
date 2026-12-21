"""Single-frequency scattering models and named ports."""
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from emepy.network import star, through


@dataclass(frozen=True)
class Pin:
    model: object
    name: str


class Model:
    def __init__(self, s, left_ports, wavelength=None):
        self.s_params = np.asarray(s, dtype=complex)[None]
        self.num_ports = len(s)
        self.left_ports, self.right_ports = left_ports, len(s) - left_ports
        self.wavelength = wavelength
        if self.s_params.shape != (1, len(s), len(s)) or min(self.left_ports, self.right_ports) <= 0:
            raise ValueError("Expected a square matrix and nonempty left and right port sets")
        self.left_pins = [f"left{i}" for i in range(self.left_ports)]
        self.right_pins = [f"right{i}" for i in range(self.right_ports)]
        self.pins = [Pin(self, name) for name in self.left_pins + self.right_pins]

    def to_simphony(self):
        """Freeze this solved network as a single-wavelength Simphony component."""
        from emepy.simphony import sampled_model

        return sampled_model(self.wavelength, self.s_params, [p.name for p in self.pins])

    def s_parameters(self, freqs=None):
        if freqs is not None and np.size(freqs) != 1:
            raise ValueError("Single-frequency model. Rebuild the layers at each wavelength")
        return self.s_params


@dataclass
class Layer:
    """One uniform section. Wavelength and length in micrometers."""
    mode_solver: object
    num_modes: int
    wavelength: float
    length: float

    def clear(self):
        self.mode_solver.clear()
        self.activated_layers = {}

    def activate_layer(self, sources=None, start=0., period_length=0., compute_modes=True):
        if sources and any(sources.values()):
            raise ValueError("Add sources to EME monitors")
        if compute_modes:
            self.mode_solver.solve()
        modes = [self.mode_solver.get_mode(i) for i in range(self.num_modes)]
        from emepy.fd import MSEMpy
        if isinstance(self.mode_solver, MSEMpy):
            for m in modes:
                m.zero_phase()
        self.activated_layers = {0: [ActivatedLayer(modes, self.wavelength, self.length)]}
        return self.activated_layers

    def get_activated_layer(self, sources=None, start=0.):
        return getattr(self, "activated_layers", None) or self.activate_layer(sources, start)


class ActivatedLayer(Model):
    def __init__(self, modes, wavelength, length, **kwargs):
        self.modes = deepcopy(list(modes))
        self.num_modes = len(modes)
        self.wavelength = wavelength
        self.length = length
        self.normalize_fields()
        self.beta = 2 * np.pi * np.asarray([m.neff for m in self.modes]) / wavelength
        super().__init__(self.propagation(length), self.num_modes, wavelength)

    def normalize_fields(self):
        for m in self.modes:
            m.normalize()

    def propagation(self, distance):
        return through(self.num_modes) * np.tile(np.exp(1j * self.beta * distance), 2)

    def calculate_s_params(self):
        return self.propagation(self.length)[None]


class ModelTools:
    @staticmethod
    def purge_spurious(modes):
        return [m for m in modes if not m.check_spurious()]

    @staticmethod
    def _prop_all(*models):
        wavelengths = {getattr(m, "wavelength", None) for m in models}
        wavelengths.discard(None)
        if len(wavelengths) > 1:
            raise ValueError("Cascade requires one wavelength")
        wavelength = next(iter(wavelengths), None)
        result, *rest = models
        for other in rest:
            if result.right_ports != other.left_ports:
                raise ValueError("Incompatible internal ports")
            s = star(result.s_parameters()[0], other.s_parameters()[0], result.right_ports)
            result = Model(s, result.left_ports, wavelength)
        return result

    @staticmethod
    def compute(model, pin_values, freq=0):
        names = [pin.name for pin in model.pins]
        unknown = set(pin_values).difference(names)
        if unknown:
            raise KeyError(f"Unknown pins {unknown}")
        incident = np.asarray([pin_values.get(name, 0) for name in names])
        return dict(zip(names, model.s_parameters([freq])[0] @ incident))


class InterfaceMultiMode(Model):
    """A single junction. The two mode counts may differ."""
    def __init__(self, layer1, layer2, *, method="admittance", **kwargs):
        from emepy.scattering import junction

        if layer1.wavelength != layer2.wavelength:
            raise ValueError("Junction requires one wavelength")
        s, self.diagnostics = junction(layer1.modes, layer2.modes, method=method, diagnostics=True, **kwargs)
        super().__init__(s, len(layer1.modes), layer1.wavelength)


class InterfaceSingleMode(InterfaceMultiMode):
    """Compatibility entry point using exactly the multimode equations."""
    def __init__(self, layer1, layer2, **kwargs):
        if len(layer1.modes) != 1 or len(layer2.modes) != 1:
            raise ValueError("Expected a single mode on each side")
        super().__init__(layer1, layer2, **kwargs)
