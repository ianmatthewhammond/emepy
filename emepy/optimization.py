from emepy.eme import EME
from emepy.geometries import Geometry, DynamicPolygon
from emepy.source import Source
from emepy.monitors import Monitor
import numpy as np
from scipy.integrate import trapezoid


class Optimization(object):
    """Optimizatoin objects store geometries and can manipulate design regions. Essentially, they form the methods needed for running shape optimizations"""

    def __init__(self, eme: "EME", geometries: list = None, mesh_z: int = 100) -> None:
        """Creates an instance of Optimization for running shape optimization"""
        self.eme = eme
        self.geometries = [] if geometries is None else geometries
        self.mesh_z = mesh_z
        self.start()

    def add_geometry(self, geometry: "Geometry") -> None:
        """Adds a Geometry object to the optimization"""
        self.geometries.append(geometry)

    def add_geometries(self, *geometries) -> None:
        """Adds any number of Geometry objects as arguments to the optimization"""
        for geometry in geometries:
            self.geometries.append(geometry)

    def get_design(self) -> list:
        """Returns the design region associated with all design geometries in the optimization"""
        design = []
        for geometry in self.geometries:
            if isinstance(geometry, DynamicPolygon):
                d = (
                    geometry.get_design()
                    if not isinstance(geometry.get_design(), np.ndarray)
                    else geometry.get_design().tolist()
                )
                design += d

        return design

    def get_design_readable(self, dimensions: int = 2) -> list:
        """Returns the design region associated with all design geometries in the optimization in a readable form (a tuple in the form (x,z) or (x,y,z)"""
        design = self.get_design()
        if not len(design):
            return ([], []) if dimensions == 2 else ([], [], [])
        elif dimensions == 2:
            x, z = (design[::2], design[1::2])
            return x, z
        elif dimensions == 3:
            x, y, z = (design[::3], design[1::3], design[2::3])
            return x, y, z
        else:
            return []

    def set_design(self, design: list) -> None:
        """Sets the design region provided for the entire system of design regions"""
        remaining_design = design[:]
        for geometry in self.geometries:
            if isinstance(geometry, DynamicPolygon):
                length = len(geometry)
                if length:
                    geometry.set_design(remaining_design[:length])
                    remaining_design = remaining_design[length:] if length < len(remaining_design) else []

    def set_design_readable(
        self, design_x: list = [], design_y: list = [], design_z: list = [], dimensions: int = 2
    ) -> None:
        """Sets the design region provided for the entire system of design regions using readable coordinates"""
        design = []
        if dimensions == 2:
            for x, z in zip(design_x, design_z):
                design.append(x)
                design.append(z)
        elif dimensions == 3:
            for x, y, z in zip(design_x, design_y, design_z):
                design.append(x)
                design.append(y)
                design.append(z)
        if len(design):
            self.set_design(design)

    def start(self) -> None:
        """Initializes the EME"""
        layers = [layer for geometry in self.geometries for layer in geometry]
        self.eme.reset(full_reset=False)
        self.eme.layers = []
        self.eme.add_layers(*layers)

    def update_eme(self) -> None:
        """Updades the eme object with geometric changes"""
        self.start()

    def get_n(self, grid_x: "np.ndarray", grid_y: "np.ndarray", grid_z: "np.ndarray") -> "np.ndarray":
        """Currently returns the n for the first design region"""
        for geometry in self.geometries:
            if isinstance(geometry, DynamicPolygon):
                return geometry.get_n(grid_x, grid_y, grid_z - grid_z[0])

    def gradient(self, grid_x: "np.ndarray", grid_y, grid_z: "np.ndarray", dp=1e-5) -> "np.ndarray":

        """Computes the gradient A_u using a finite difference"""

        # Get initial design
        design = list(self.get_design())
        if not np.isfinite(dp) or dp <= 0:
            raise ValueError("dp must be positive")

        # Final jacobian setup
        jacobian = np.zeros(
            (3, 3, grid_x.shape[0] - 1, grid_y.shape[0] - 1, grid_z.shape[0] - 1, len(design)), dtype=complex
        )

        # Get gradients
        for i, d in enumerate(design):

            try:
                design[i] = d + dp
                self.set_design(design)
                A_up = self.get_n(grid_x, grid_y, grid_z) ** 2
                design[i] = d - dp
                self.set_design(design)
                A_down = self.get_n(grid_x, grid_y, grid_z) ** 2
                gradient = (A_up - A_down) / (2 * dp)
            finally:
                design[i] = d
                self.set_design(design)

            # Assign gradient
            jacobian[0, 0, :, :, :, i] = gradient
            jacobian[1, 1, :, :, :, i] = gradient
            jacobian[2, 2, :, :, :, i] = gradient

        return jacobian

    def get_design_region(self) -> tuple:
        z_start, z_end = (0, 0)
        for geometry in self.geometries:
            if isinstance(geometry, DynamicPolygon):
                z_end += geometry.length
                break
            else:
                z_start += geometry.length
                z_end += geometry.length
        return z_start, z_end

    def forward_run(self) -> tuple:
        """Computes the forward run for the adjoint formulation"""

        # Clear the eme and ensure design is inside
        self.start()

        # Find where monitor should be in range of only the design region
        z_start, z_end = self.get_design_region()

        # Use the actual exterior ports. The two field monitors are diagnostic.
        forward_monitor = self.eme.add_monitor(axes="xyz", mesh_z=self.mesh_z)
        fom_monitor = self.eme.add_monitor(axes="xy", location=self.eme._get_total_length()*self.eme.num_periods)
        adjoint_monitor = self.eme.add_monitor(
            axes="xyz", mesh_z=self.mesh_z, sources=self.set_adjoint_sources(1.)
        )
        self.eme.propagate()

        # Get near results
        grid_x, grid_y, grid_z, field_x = forward_monitor.get_array("Ex", z_range=(z_start, z_end))
        field_x = 0.125 * (
            field_x[1:, 1:, 1:]
            + field_x[1:, :-1, 1:]
            + field_x[:-1, 1:, 1:]
            + field_x[:-1, :-1, 1:]
            + field_x[1:, 1:, :-1]
            + field_x[1:, :-1, :-1]
            + field_x[:-1, 1:, :-1]
            + field_x[:-1, :-1, :-1]
        )
        field_y = forward_monitor.get_array("Ey", z_range=(z_start, z_end))[3]
        field_y = 0.125 * (
            field_y[1:, 1:, 1:]
            + field_y[1:, :-1, 1:]
            + field_y[:-1, 1:, 1:]
            + field_y[:-1, :-1, 1:]
            + field_y[1:, 1:, :-1]
            + field_y[1:, :-1, :-1]
            + field_y[:-1, 1:, :-1]
            + field_y[:-1, :-1, :-1]
        )
        field_z = forward_monitor.get_array("Ez", z_range=(z_start, z_end))[3]
        field_z = 0.125 * (
            field_z[1:, 1:, 1:]
            + field_z[1:, :-1, 1:]
            + field_z[:-1, 1:, 1:]
            + field_z[:-1, :-1, 1:]
            + field_z[1:, 1:, :-1]
            + field_z[1:, :-1, :-1]
            + field_z[:-1, 1:, :-1]
            + field_z[:-1, :-1, :-1]
        )
        field = np.array([field_x, field_y, field_z])

        forward_results = (grid_x, grid_y, grid_z, field, forward_monitor, fom_monitor)

        # Save adjoint results
        a_grid_x, a_grid_y, a_grid_z, a_field_x = adjoint_monitor.get_array("Ex", z_range=(z_start, z_end))
        a_field_x = 0.125 * (
            a_field_x[1:, 1:, 1:]
            + a_field_x[1:, :-1, 1:]
            + a_field_x[:-1, 1:, 1:]
            + a_field_x[:-1, :-1, 1:]
            + a_field_x[1:, 1:, :-1]
            + a_field_x[1:, :-1, :-1]
            + a_field_x[:-1, 1:, :-1]
            + a_field_x[:-1, :-1, :-1]
        )
        a_field_y = adjoint_monitor.get_array("Ey", z_range=(z_start, z_end))[3]
        a_field_y = 0.125 * (
            a_field_y[1:, 1:, 1:]
            + a_field_y[1:, :-1, 1:]
            + a_field_y[:-1, 1:, 1:]
            + a_field_y[:-1, :-1, 1:]
            + a_field_y[1:, 1:, :-1]
            + a_field_y[1:, :-1, :-1]
            + a_field_y[:-1, 1:, :-1]
            + a_field_y[:-1, :-1, :-1]
        )
        a_field_z = adjoint_monitor.get_array("Ez", z_range=(z_start, z_end))[3]
        a_field_z = 0.125 * (
            a_field_z[1:, 1:, 1:]
            + a_field_z[1:, :-1, 1:]
            + a_field_z[:-1, 1:, 1:]
            + a_field_z[:-1, :-1, 1:]
            + a_field_z[1:, 1:, :-1]
            + a_field_z[1:, :-1, :-1]
            + a_field_z[:-1, 1:, :-1]
            + a_field_z[:-1, :-1, :-1]
        )
        a_field = np.array([a_field_x, a_field_y, a_field_z])

        self.adjoint_results = (a_grid_x, a_grid_y, a_grid_z, a_field, adjoint_monitor)

        return forward_results

    def overlap(self, E1x, E1y, H1x, H1y, E2x, E2y, H2x, H2y, x, y):
        term1 = np.conj(E1x) * H2y - np.conj(E1y) * H2x
        term2 = E2x * np.conj(H1y) - E2y * np.conj(H1x)
        return trapezoid(trapezoid(term1 + term2, y, axis=1), x, axis=0)

    def objective_gradient(self, monitor: "Monitor"):
        """Computes the objective function gradient to the sources for the adjoint formulation"""

        # Compute power in end
        x, y, Ex = monitor.get_array(component="Ex")
        _, _, Ey = monitor.get_array(component="Ey")
        _, _, Hx = monitor.get_array(component="Hx")
        _, _, Hy = monitor.get_array(component="Hy")

        # Reference mode
        if self.eme.am_master():
            reference_mode = self.eme.activated_layers[0][-1].modes[0]
            r_Ex = reference_mode.Ex
            r_Ey = reference_mode.Ey
            r_Hx = reference_mode.Hx
            r_Hy = reference_mode.Hy
            norm = np.abs(self.overlap(r_Ex, r_Ey, r_Hx, r_Hy, r_Ex, r_Ey, r_Hx, r_Hy, x, y))
            r_Ex = r_Ex / norm
            r_Ey = r_Ey / norm
            r_Hx = r_Hx / norm
            r_Hy = r_Hy / norm

            # Compute overlap
            overlap = self.overlap(Ex, Ey, Hx, Hy, r_Ex, r_Ey, r_Hx, r_Hy, x, y)
        else:
            overlap = 0

        if self.eme.parallel:
            overlap = self.eme.comm.bcast(overlap, root=0)

        # Wirtinger derivative with respect to the complex conjugate of
        # the outgoing coefficient. This is a monitor diagnostic only.
        return np.conj(overlap), np.abs(overlap) ** 2

    def set_adjoint_sources(self, f_x: complex = 0 + 0j):
        """Legacy diagnostic excitation at the exterior of the final layer."""
        return [Source(z=self.eme._get_total_length()*self.eme.num_periods, mode_coeffs=[f_x], k=-1)]

    def adjoint_run(self, sources: list):
        """Scale the diagnostic reverse field without rescaling the cached result."""
        from copy import deepcopy
        x, y, z, field, monitor = deepcopy(self.adjoint_results)
        factor = sources[0].mode_coeffs[0]
        field *= factor
        monitor.field[:-1] *= factor
        return x, y, z, field, monitor

    def _port_differences(self, design, coordinates, dp, volume):
        """Reference for an arbitrary EME geometry. Always restore the center."""
        x = np.asarray(design)
        if (x.shape != (len(self.get_design()),) or not np.isrealobj(x)
                or not np.isfinite(x).all() or not np.isfinite(dp) or dp <= 0):
            raise ValueError("Expected a finite design and a positive difference step")
        x = x.astype(float)

        def transmission(p):
            self.set_design(p.tolist())
            self.start()
            s = self.eme.s_parameters()[0]
            return float(abs(s[self.eme.network.left_ports, 0]) ** 2)

        initial = list(self.get_design())
        result = []
        try:
            for i in coordinates:
                delta = np.zeros_like(x)
                delta[i] = dp
                result.append((transmission(x+delta)-transmission(x-delta))/(2*dp))
            self.set_design(x.tolist())
            self.start()
            if volume:
                monitor = self.eme.add_monitor(axes="xyz", mesh_z=self.mesh_z)
            else:
                monitor = self.eme.add_monitor(axes="xy", location=self.eme._get_total_length()*self.eme.num_periods)
            self.eme.propagate()
            port = self.eme.network.left_ports
            value = float(abs(self.eme.network.s_params[0,port,0]) ** 2)
            return value, np.array(result), monitor
        except Exception:
            self.set_design(initial)
            self.start()
            raise

    def optimize(self, design: list, dp=1e-5):
        """Return fundamental |S21|², centered shape differences and a volume monitor.

        Success leaves the requested design active. Failure restores the previous design.
        This compatibility path solves perturbed devices. For analytic multimode
        taper derivatives use emepy.design.Taper.value_and_grad with Strip.
        """
        return self._port_differences(design, range(len(design)), dp, True)

    def compute_final_gradient(self, lamdagger, A_u, X):
        """Retired because the sampled product gave wrong-sign gradients."""
        raise NotImplementedError(
            "The monitor product is not a valid EME derivative. Use optimize for "
            "centered differences or emepy.design.Taper.value_and_grad for strip adjoints."
        )

    def draw(self) -> None:
        self.start()
        self.eme.draw()

    def plot_gradients(self, gradients, monitor) -> None:

        # Get the gradients
        from matplotlib import pyplot as plt
        design_x, design_z = self.get_design_readable()
        z_start, z_end = self.get_design_region()
        vertices_gradients = np.array([[z, x] for z, x in zip(gradients[1::2], gradients[::2])])
        vertices_origins = np.array([[z + z_start, x] for z, x in zip(design_z, design_x)]).T

        # Get n
        grid_x, grid_z, n_original = monitor.get_array(axes="xz", component="n")
        n_grid_z = np.array([i for i in grid_z if i >= z_start and i <= z_end])
        n = self.get_n(grid_x, None, n_grid_z)

        # Plot gradients
        plt.imshow(np.real(n_original[::-1]), extent=[grid_z[0], grid_z[-1], grid_x[0], grid_x[-1]], cmap="Greys")
        plt.imshow(np.real(n[::-1]), extent=[z_start, z_end, grid_x[0], grid_x[-1]], cmap="Greys")
        plt.quiver(*vertices_origins, vertices_gradients[:, 0], vertices_gradients[:, 1], color="r")

    def calculate_fd_gradient(
        self,
        num_gradients: int = 1,
        dp: float = 1e-4,
        rand: "np.random.RandomState" = None,
        idx: list = None,
        design: list = None,
    ):
        """Check selected x coordinates. idx contains zero-based vertex indices."""
        design = self.get_design() if design is None else design
        count = len(design) // 2
        if idx is None:
            if not 1 <= num_gradients <= count:
                raise ValueError("Invalid number of x coordinates")
            idx = (np.random if rand is None else rand).choice(count, num_gradients, replace=False)
        chosen = np.asarray(idx)
        if (chosen.ndim != 1 or not len(chosen) or chosen.dtype.kind not in "iu"
                or np.any(chosen < 0) or np.any(chosen >= count)):
            raise ValueError("Invalid vertex indices")
        value, grad, monitor = self._port_differences(design, 2*chosen.astype(int), dp, False)
        return grad.tolist(), idx, value, monitor
