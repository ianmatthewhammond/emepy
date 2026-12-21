import numpy as np
from typing import Callable

from emepy.mode import Mode, Mode1D, EigenMode
from emepy.tools import interp, Si, SiO2, get_epsfunc, rectangle_to_n


class ModeSolver(object):
    """The ModeSolver object is the heart of finding eigenmodes for use in eigenmode expansion or simple examination. This parent class should be inherited and used as a wrapper for certain modules such as EMpy, Lumerical, Pickled data, Neural Networks, etc."""

    def __init__(self, **kwargs) -> None:
        """ModeSolver class constructor"""
        raise NotImplementedError

    def solve(self) -> None:
        """Solves the eigenmode solver for the specific eigenmodes of desire"""
        raise NotImplementedError

    def clear(self) -> None:
        """Clears the modesolver's eigenmodes to make memory"""
        raise NotImplementedError

    def get_mode(self, mode_num: int) -> EigenMode:
        """Must extract the mode of choice

        Parameters
        ----------
        mode_num : int
            index of the mode of choice
        """
        raise NotImplementedError


class ModeSolver1D(ModeSolver):
    pass


class MSEMpy(ModeSolver):
    """Electromagnetic Python Modesolver. Uses the EMpy library See Modesolver. Parameterizes the cross section as a rectangular waveguide."""

    def __init__(
        self,
        wl: float = 1.55,
        width: float = None,
        thickness: float = None,
        num_modes: int = 1,
        cladding_width: float = 2.5,
        cladding_thickness: float = 2.5,
        core_index: float = None,
        cladding_index: float = None,
        x: "np.ndarray" = None,
        y: "np.ndarray" = None,
        mesh: int = 128,
        accuracy: float = 1e-8,
        boundary: str = "0000",
        epsfunc: Callable[["np.ndarray", "np.ndarray"], "np.ndarray"] = None,
        n: "np.ndarray" = None,
        PML: bool = False,
        subpixel: bool = True,
        center: tuple = (0, 0),
        **kwargs
    ) -> None:
        """MSEMpy class constructor

        Parameters
        ----------
        wl : number
            wavelength of the eigenmodes
        width : number
            width of the core in the cross section
        thickness : number
            thickness of the core in the cross section
        num_modes : int
            number of modes to solve for (default:1)
        cladding_width : number
            width of the cladding in the cross section (default:5)
        cladding_thickness : number
            thickness of the cladding in the cross section (default:5)
        core_index : number
            refractive index of the core (default:Si)
        cladding_index : number
            refractive index of the cladding (default:SiO2)
        mesh : int
            number of mesh points in each direction (xy)
        x : numpy array
            the cross section grid in the x direction (z propagation) (default:None)
        y : numpy array
            the cross section grid in the y direction (z propagation) (default:None)
        mesh : int
            the number of mesh points in each xy direction
        accuracy : number
            the minimum accuracy of the finite difference solution (default:1e-8)
        boundary : string
            the boundaries according to the EMpy library (default:"0000")
        epsfunc : function
            the function which defines the permittivity based on a grid (see EMpy library) (default:"0000")
        n : numpy array
            2D profile of the refractive index
        PML : bool
            if True, will use PML boundaries. Only works for Tidy3D, not EMpy. Default : False, PEC
        subpixel : bool
            if true, will use subpixel smoothing, assuming asking for a waveguide cross section and not providing an index map (recommended)
        """

        # Cell averaging removes the nominal center from epsfunc. Preserve
        # that provenance only when the built-in rectangle set the material.
        self._nominal_rectangle = None
        if epsfunc is None and n is None and width is not None and thickness is not None:
            self._nominal_rectangle = (tuple(center), bool(subpixel))
        self.wl = wl
        self.width = width
        self.thickness = thickness
        self.num_modes = num_modes
        self.cladding_width = cladding_width
        self.cladding_thickness = cladding_thickness
        self.core_index = core_index if core_index is not None else Si(wl)
        self.cladding_index = cladding_index if cladding_index is not None else SiO2(wl)
        self.x = (
            x
            if x is not None
            else np.linspace(-0.5 * cladding_width, 0.5 * cladding_width, mesh)
        )
        self.y = (
            y
            if y is not None
            else np.linspace(-0.5 * cladding_thickness, 0.5 * cladding_thickness, mesh)
        )
        self.mesh = mesh
        self.accuracy = accuracy
        self.boundary = boundary
        self.epsfunc = epsfunc
        self.n = n
        self.PML = PML

        if (epsfunc is None and width is None and thickness is not None
                and n is not None and np.shape(n) == (len(self.x) - 1,)):
            # A 1D cell profile, e.g. DynamicRect2D. Preserve the original
            # node grid and extend into y with the same fill rule as the leads.
            y0, y1 = self.y[:-1] - center[1], self.y[1:] - center[1]
            fill = np.maximum(0, np.minimum(y1, thickness/2) - np.maximum(y0, -thickness/2)) / (y1-y0)
            if not subpixel:
                fill = (np.abs(y0 + y1) <= thickness).astype(float)
            profile = self.cladding_index + (np.asarray(n)[:, None] - self.cladding_index) * fill
            self.epsfunc = get_epsfunc(
                None, None, cladding_width, cladding_thickness, self.core_index, self.cladding_index,
                profile=profile, nx=(self.x[1:]+self.x[:-1])/2, ny=(self.y[1:]+self.y[:-1])/2,
            )
        elif epsfunc is None and (not subpixel or self.width is None):
            self.epsfunc = get_epsfunc(
                self.width,
                self.thickness,
                self.cladding_width,
                self.cladding_thickness,
                self.core_index,
                self.cladding_index,
                profile=self.n,
                center=center,
                nx=self.x,
                ny=self.y,
            )
        elif epsfunc is None and subpixel and (self.width is not None):
            n = rectangle_to_n(
                center,
                self.width,
                self.thickness,
                self.x,
                self.y,
                subpixel,
                self.core_index,
                self.cladding_index,
            )
            # EMpy samples at the centers of the original node grid.
            self.epsfunc = get_epsfunc(
                None,
                None,
                self.cladding_width,
                self.cladding_thickness,
                self.core_index,
                self.cladding_index,
                profile=n,
                nx=(self.x[1:] + self.x[:-1]) / 2,
                ny=(self.y[1:] + self.y[:-1]) / 2,
            )

        self.after_x = self.x
        self.after_y = self.y
        self.n = np.sqrt(self.epsfunc(self.x, self.y))

    def solve(self) -> ModeSolver:
        """Solves for the eigenmodes"""
        from EMpy.modesolvers.FD import VFDModeSolver

        if self.PML:
            raise NotImplementedError("MSEMpy does not implement PML")
        self.solver = VFDModeSolver(
            self.wl, self.x, self.y, self.epsfunc, self.boundary
        ).solve(self.num_modes, self.accuracy)
        return self

    def clear(self) -> ModeSolver:
        """Clears the modesolver's eigenmodes to make memory"""

        self.solver = None
        return self

    def get_mode(self, mode_num: int = 0) -> EigenMode:
        """Get the indexed mode number

        Parameters
        ----------
        mode_num : int
            index of the mode of choice

        Returns
        -------
        Mode
            the eigenmode of index mode_num
        """
        raw = self.solver.modes[mode_num]
        x, y = raw.get_x(), raw.get_y()
        # EMpy samples E at cell centers and H at nodes. Collocate on the
        # node grid with constant continuation at the outer half cells.
        return Mode(
            x=x, y=y, wl=self.wl, neff=raw.neff,
            Hx=raw.Hx.copy(), Hy=raw.Hy.copy(), Hz=raw.Hz.copy(),
            Ex=interp(x, y, x, y, raw.Ex, True),
            Ey=interp(x, y, x, y, raw.Ey, True),
            Ez=interp(x, y, x, y, raw.Ez, True),
            n=np.sqrt(self.epsfunc(x, y)),
        )

    def plot_material(self) -> None:
        """Plots the index of refraction profile"""
        from matplotlib import pyplot as plt

        plt.imshow(
            np.real(self.n).T,
            extent=[self.x[0], self.x[-1], self.y[0], self.y[-1]],
            cmap="Greys",
        )
        plt.colorbar()
        plt.title("Index of Refraction")
        plt.xlabel("x (µm)")
        plt.ylabel("y (µm)")


class MSTidy3D(MSEMpy):
    def solve(self) -> ModeSolver:
        """Solves for the eigenmodes"""
        from tidy3d.plugins.mode.solver import compute_modes
        import tidy3d as td
        from types import SimpleNamespace

        bound_x = 0.5 * (self.x[1:] + self.x[:-1])
        bound_x = np.insert(bound_x, 0, bound_x[0] - np.diff(bound_x)[0])
        bound_x = np.insert(bound_x, len(bound_x), bound_x[-1] + np.diff(bound_x)[-1])

        bound_y = 0.5 * (self.y[1:] + self.y[:-1])
        bound_y = np.insert(bound_y, 0, bound_y[0] - np.diff(bound_y)[0])
        bound_y = np.insert(bound_y, len(bound_y), bound_y[-1] + np.diff(bound_y)[-1])

        (E, H), neff = compute_modes(
            eps_cross=np.array([self.n**2, self.n**2, self.n**2]),
            coords=(bound_x, bound_y),
            freq=td.constants.C_0 / (self.wl),
            mode_spec=SimpleNamespace(
                num_modes=int(self.num_modes),
                bend_radius=None,
                bend_axis=1,
                angle_theta=0.0,
                angle_phi=0.0,
                num_pml=(0, 0) if not self.PML else (20, 20),
                target_neff=self.core_index,
                precision="single",
                filter_pol=None,
            ),
        )

        self.modes = [
            Mode(
                self.x,
                self.y,
                self.wl,
                neff[i],
                H[0, :, :, 0, i],
                H[1, :, :, 0, i],
                H[2, :, :, 0, i],
                E[0, :, :, 0, i],
                E[1, :, :, 0, i],
                E[2, :, :, 0, i],
                self.n,
            )
            for i in range(self.num_modes)
        ]

        return self

    def clear(self) -> ModeSolver:
        """Clears the modesolver's eigenmodes to make memory"""

        self.solver = None
        return self

    def get_mode(self, mode_num: int = 0) -> EigenMode:
        return self.modes[mode_num]
