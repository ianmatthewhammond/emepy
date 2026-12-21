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
        result, *rest = models
        for other in rest:
            if result.right_ports != other.left_ports:
                raise ValueError("Incompatible internal ports")
            s = star(result.s_parameters()[0], other.s_parameters()[0], result.right_ports)
            result = Model(s, result.left_ports, result.wavelength)
        return result

    @staticmethod
    def compute(model, pin_values, freq=0):
        names = [pin.name for pin in model.pins]
        unknown = set(pin_values).difference(names)
        if unknown:
            raise KeyError(f"Unknown pins {unknown}")
        incident = np.asarray([pin_values.get(name, 0) for name in names])
        return dict(zip(names, model.s_parameters([freq])[0] @ incident))


class InterfaceSingleMode(Model):
    """The InterfaceSingleMode class represents the interface between two different layers. This class is an approximation to speed up the process and can ONLY be used during single mode EME."""

    def __init__(self, layer1: "Layer", layer2: "Layer", **kwargs) -> None:
        """InterfaceSingleMode class constructor

        Parameters
        ----------
        layer1 : Layer
            the left Layer object of the interface
        layer2 : Layer
            the right Layer object of the interface
        """

        self.layer1 = layer1
        self.layer2 = layer2
        self.num_modes = 1
        self.left_ports = 1
        self.right_ports = 1
        self.num_ports = self.left_ports + self.right_ports
        self.left_pins = ["left" + str(i) for i in range(self.left_ports)]
        self.right_pins = ["right" + str(i) for i in range(self.right_ports)]

        # create the pins for the model
        pins = []
        for name in self.left_pins:
            pins.append(Pin(self, name))
        for name in self.right_pins:
            pins.append(Pin(self, name))
        self.pins = pins
        self.solve()

    def s_parameters(self, freqs: "np.ndarray" = None) -> "np.ndarray":
        """Returns the scattering matrix.

        Returns
        -------
        numpy array
            the scattering matrix
        """

        return self.s_params

    def solve(self) -> None:
        """Solves for the scattering matrix based on transmission and reflection"""

        s = np.zeros((2 * self.num_modes, 2 * self.num_modes), dtype=complex)

        for inp in range(len(self.layer1.modes)):
            for outp in range(len(self.layer2.modes)):

                left_mode = self.layer1.modes[inp]
                right_mode = self.layer2.modes[outp]

                r, t = self.get_values(left_mode, right_mode)

                s[outp, inp] = r
                s[outp + self.num_modes, inp] = t

        for inp in range(len(self.layer2.modes)):
            for outp in range(len(self.layer1.modes)):

                left_mode = self.layer1.modes[outp]
                right_mode = self.layer2.modes[inp]

                r, t = self.get_values(right_mode, left_mode)

                s[outp, inp + self.num_modes] = t
                s[outp + self.num_modes, inp + self.num_modes] = r

        self.s_params = s.reshape((1, 2 * self.num_modes, 2 * self.num_modes))

    def get_values(self, left: object, right: object) -> tuple:
        """Returns the reflection and transmission coefficient based on the two modes

        Parameters
        ----------
        left : object
            leftside eigenmode
        right : object
            rightside eigenmode

        Returns
        -------
        r : number
            reflection coefficient
        t : number
            transmission coefficient
        """

        a = 0.5 * left.inner_product(right) + 0.5 * right.inner_product(left)
        b = 0.5 * left.inner_product(right) - 0.5 * right.inner_product(left)

        t = (a ** 2 - b ** 2) / a
        r = 1 - t / (a + b)

        return -r, t

    def clear(self) -> None:
        """Clears the scattering matrix in the object"""

        self.s_params = None


class InterfaceMultiMode(Model):
    """The InterfaceMultiMode class represents the interface between two different layers."""

    def __init__(self, layer1: "Layer", layer2: "Layer", **kwargs) -> None:
        """InterfaceMultiMode class constructor

        Parameters
        ----------
        layer1 : Layer
            the left Layer object of the interface
        layer2 : Layer
            the right Layer object of the interface
        """

        self.layer1 = layer1
        self.layer2 = layer2
        self.left_ports = layer1.right_ports
        self.right_ports = layer2.left_ports
        self.left_pins = ["left" + str(i) for i in range(self.left_ports)]
        self.right_pins = ["right" + str(i) for i in range(self.right_ports)]

        # create the pins for the model
        pins = []
        for name in self.left_pins:
            pins.append(Pin(self, name))
        for name in self.right_pins:
            pins.append(Pin(self, name))

        self.pins = pins
        self.num_ports = layer1.right_ports + layer2.left_ports
        self.solve()

    def s_parameters(self, freqs: "np.ndarray" = None) -> "np.ndarray":

        return self.s_params

    def solve(self) -> None:
        """Solves for the scattering matrix based on transmission and reflection"""

        s = np.zeros((self.num_ports, self.num_ports), dtype=complex)

        # Forward values
        for p in range(self.left_ports):

            ts = self.get_t(p, self.layer1, self.layer2, self.left_ports)
            rs = self.get_r(p, ts, self.layer1, self.layer2, self.left_ports)

            for t in range(len(ts)):
                s[self.left_ports + t][p] = ts[t]
            for r in range(len(rs)):
                s[r][p] = rs[r]

        # Reverse values
        for p in range(self.right_ports):

            ts = self.get_t(p, self.layer2, self.layer1, self.right_ports)
            rs = self.get_r(p, ts, self.layer2, self.layer1, self.right_ports)

            for t in range(len(ts)):
                s[t][self.left_ports + p] = ts[t]
            for r in range(len(rs)):
                s[self.left_ports + r][self.left_ports + p] = rs[r]

        # Keep s params and clear the layers
        self.s_params = s.reshape((1, self.num_ports, self.num_ports))
        self.layer1 = None
        self.layer2 = None

    def get_t(self, p: int, left: "object", right: "object", curr_ports: int) -> "np.ndarray":
        """Returns the transmission coefficient based on the two modes

        Parameters
        ----------
        p : int
            port number to look at
        left : Mode
            leftside eigenmode
        right : Mode
            rightside eigenmode
        curr_ports : int
            total number of ports

        Returns
        -------
        np.ndarray
            transmission coefficients
        """

        # Ax = b
        A = np.array(
            [
                [
                    right.modes[k].inner_product(left.modes[i]) + left.modes[i].inner_product(right.modes[k])
                    for k in range(self.num_ports - curr_ports)
                ]
                for i in range(curr_ports)
            ]
        )
        b = np.array([0 if i != p else 2 * left.modes[p].inner_product(left.modes[p]) for i in range(curr_ports)])
        x = np.matmul(np.linalg.pinv(A), b)

        return x

    def get_r(self, p: int, x: "np.ndarray", left: object, right: object, curr_ports: int) -> "np.ndarray":
        """Returns the transmission coefficient based on the two modes

        Parameters
        ----------
        p : int
            port number to look at
        x : np.ndarray
            transmission coefficients
        left : Mode
            leftside eigenmode
        right : Mode
            rightside eigenmode
        curr_ports : int
            total number of ports

        Returns
        -------
        r : number
            reflection coefficient
        """

        rs = np.array(
            [
                np.sum(
                    [
                        (right.modes[k].inner_product(left.modes[i]) - left.modes[i].inner_product(right.modes[k]))
                        * x[k]
                        for k in range(self.num_ports - curr_ports)
                    ]
                )
                / (2 * left.modes[i].inner_product(left.modes[i]))
                for i in range(curr_ports)
            ]
        )

        return rs

    def clear(self) -> None:
        """Clears the scattering matrix in the object"""

        self.s_params = None
