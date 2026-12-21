import numpy as np
import numpy



class Monitor(object):
    """Monitor objects store fields during propagation for user visualization. Three types of monitors exist: 3D, 2D, and 1D."""

    def __init__(
        self,
        axes: str = "xz",
        dimensions: tuple = (1, 1),
        components: list = ["E"],
        z_range: tuple = None,
        grid_x: np.array = None,
        grid_y: np.array = None,
        grid_z: np.array = None,
        location: float = None,
        sources: list = [],
        adjoint_n: bool = True,
        total_length: float = 0.0,
    ) -> None:
        """Monitor class constructor0

        Parameters
        ----------
        axes : string
            the spacial axes to capture fields in. Options : 'xz' (default), 'xy', 'yz', 'xyz', 'x', 'y', 'z'. Note, propagation is always in z. (default: "xy")
        dimensions : tuple
            the spacial dimensions of the resulting field (default: (1,1))
        components : list
            list of the field components to store from ('E','H','Ex','Ey','Ez','Hx','Hy','Hz) (default: ["E"])
        z_range : tuple
            tuple or list of the form (start, end) representing the range of the z values to extract (default: None)
        grid_x : numpy array (default: None)
            1d x grid
        grid_y : numpy array (default: None)
            1d y grid
        grid_z : numpy array (default: None)
            1d z grid
        location : float
            the location in z if the monitor represents "xy" axes (default: None)
        sources : list[Source]
            sources to use for the monitor (default:[])
        adjoint_n : bool
            if true will use the "continuous" n used for adjoint
        """

        # Ensure z range is in proper format
        if not (axes in ["xy", "yx"]):
            try:
                if z_range is None:
                    self.start, self.end = [grid_z[0], grid_z[-1]]
                else:
                    self.start, self.end = z_range
            except Exception as e:
                raise Exception(
                    "z_range should be a tuple or list of the form (start, end)"
                    " representing the range of the z values to extract where start "
                    "and end are floats such as (0, 1) for a 1 µm range"
                ) from e

        # Check axes
        if axes == "xz" or axes == "zx":
            self.axes = "xz"
        elif axes == "yz" or axes == "zy":
            self.axes = "yz"
        elif axes in ["xyz", "yxz", "xzy", "yzx", "zxy", "zyx"]:
            self.axes = "xyz"
        elif axes in ["xy", "yx"]:
            self.axes = "xy"
        else:
            raise Exception(
                f"Monitor setup {axes} has not yet been implemented. Please choose from"
                " the following implemented monitor types: ['xy','yz','xz','xyz']"
            )

        # Set parameters globally
        self.adjoint_n = adjoint_n
        self.dimensions = dimensions
        self.field = np.zeros(dimensions, dtype=complex)
        self.lengths = grid_z.tolist()
        self.sources = sources
        self.left_source = False
        self.right_source = False
        self.components = components
        self.layers = {}
        self.grid_x = grid_x
        self.grid_y = grid_y
        self.grid_z = grid_z
        self.location = location
        self.total_length = total_length
        self.xy_monitors = []

    def reset_monitor(self) -> None:
        """Resets the fields in the monitor"""
        self.field.fill(0)
        # self.sources = []
        # self.left_source = False
        # self.right_source = False

    def get_z_list(self, start: float, end: float) -> list:
        """Finds all the points in z between start and end

        Parameters
        ----------
        start : float
            starting point in z
        end : float
            ending point in z

        Returns
        -------
        list[tuples]
            A list of tuples that take the format (i, l) where i is the index of the z point and l is the z point for all z points in the range
        """
        return [(i, l) for i, l in enumerate(self.lengths) if start <= l <= end]

    def normalize(self) -> None:
        """Normalizes the entire field to 1"""
        self.field[:-1] /= 1  # np.max(np.abs(self.field[:-1, :, 0]))

    def get_array(
        self,
        component: str = "Hy",
        axes: str = None,
        location: float = None,
        z_range: tuple = None,
        grid_x: np.array = None,
        grid_y: np.array = None,
    ) -> "numpy.ndarray":
        """Creates a matplotlib axis displaying the provides field component

        Parameters
        ----------
        component : str
            field component from "['Ex','Ey','Ez','Hx','Hy','Hz','E','H']"
        axes : str
            the spacial axes to capture fields in. Options : 'xz' (default), 'xy', 'yz', 'xyz', 'x', 'y', 'z'. Note, propagation is always in z.
        location : float
            if taken from 3D fields, users can specify where to take their 2D slice. If axes is 'xz', location refers to the location in y and 'yz' refers to a location in x and 'xy' refers to a location in z
        z_range : tuple
            tuple or list of the form (start, end) representing the range of the z values to extract
        grid_x : numpy array
            custom x grid to interpolate onto
        grid_y : numpy array
            custom y grid to interpolate onto

        Returns
        -------
        numpy array
            the requested field
        """

        from scipy.interpolate import interp1d

        axes = self.axes if axes is None else "".join(sorted(axes))
        if axes not in ("xy","xz","yz","xyz") or not set(axes).issubset(self.axes):
            raise ValueError(f"Cannot extract {axes} from {self.axes}")
        grids = dict(x=self.grid_x, y=self.grid_y, z=self.grid_z)

        def component_values(name):
            field = self.field[self.components.index(name)]
            for dim, axis in reversed(list(enumerate(self.axes))):
                if axis not in axes:
                    grid = grids[axis]
                    index = (0 if axis == "z" else len(grid)//2) if location is None else np.argmin(abs(grid-location))
                    field = np.take(field, index, axis=dim)
            return field

        if component in ("E", "H"):
            field = sum(abs(component_values(component+a))**2 for a in "xyz")
        else:
            field = component_values(component)
        if "z" in axes and z_range is not None:
            z = grids["z"]
            selection = (z >= z_range[0]-1e-13) & (z <= z_range[1]+1e-13)
            if not np.any(selection):
                raise ValueError("No data within z_range")
            field = field[..., selection]
            grids["z"] = z[selection]
        for axis, target in (("x", grid_x), ("y", grid_y)):
            if axis in axes and target is not None:
                old = grids[axis]
                grids[axis] = np.asarray(target)
                field = interp1d(old, field, axis=axes.index(axis), bounds_error=True)(target)
        return [*(grids[a] for a in axes), field]

    def get_source_visual(self, min, max) -> "numpy.ndarray":
        """Returns a mask with lines indicating where a source is"""
        srcs = []
        if self.right_source:
            srcx = [self.total_length, self.total_length]
            srcy = [min, max]
            srcs.append((srcx, srcy))
        if self.left_source:
            srcx = [0, 0]
            srcy = [min, max]
            srcs.append((srcx, srcy))
        for source in self.sources:
            srcx = [source.z, source.z]
            srcy = [min, max]
            srcs.append((srcx, srcy))

        return srcs

    def get_xy_monitor_visual(self, min, max) -> "numpy.ndarray":
        """Returns a mask with lines indicating where a source is"""
        xy_monitors = []
        for monitor in self.xy_monitors:
            srcx = [monitor.location, monitor.location]
            srcy = [min, max]
            xy_monitors.append((srcx, srcy))

        return xy_monitors

    def visualize(
        self,
        ax: "matplotlib.axes.Axes" = None,
        component: str = "Hy",
        axes: str = None,
        location: float = 0,
        z_range: tuple = None,
        show_geometry: bool = True,
        show_sources: bool = True,
        show_xy_monitors: bool = False,
    ) -> "matplotlib.image.AxesImage":
        """Creates a matplotlib axis displaying the provides field component

        Parameters
        ----------
        ax : matplotlib axis
            the axis object created when calling plt.figure() or plt.subplots(), if None (default) then the plt interface will be used
        component : string
            field component from "['Ex','Ey','Ez','Hx','Hy','Hz','E','H']"
        axes : string
            the spacial axes to capture fields in. Options : 'xz' (default), 'xy', 'yz', 'xyz', 'x', 'y', 'z'. Note, propagation is always in z.
        location : float
            if taken from 3D fields, users can specify where to take their 2D slice. If axes is 'xz', location refers to the location in y and 'yz' refers to a location in x and 'xy' refers to a location in z.
        z_range : tuple
            tuple or list of the form (start, end) representing the range of the z values to extract
        show_geometry : bool
            if true, will display the geometry faintly under the field profiles (default: True)
        show_sources : bool
            if true, will display a red line indicating where a source is (default: True)

        Returns
        -------
        matplotlib.image.AxesImage
            the image used to plot the index profile
        """
        from matplotlib import pyplot as plt

        # Only 2D fields can be generated
        if axes in ["xyz", "yxz", "xzy", "yzx", "zxy", "zyx"]:
            raise Exception(
                "3D fields can be extracted using get_array or visualized on a 2D plane via an axes of xz or yz"
            )

        if axes is None:
            axes = self.axes

        if axes in ["xz", "zx"]:
            axes = "xz"
        elif axes in ["yz", "zy"]:
            axes = "yz"
        elif axes in ["xy", "yx"]:
            axes = "xy"
        else:
            raise Exception("Incorrect axes format")

        show_geometry = show_geometry and "n" in self.components
        if show_geometry:
            yn, zn, n = self.get_array(component="n", axes=axes, location=location, z_range=z_range)
        y, z, field = self.get_array(component=component, axes=axes, location=location, z_range=z_range)

        # Color map lookup table
        cmap_lookup = {
            "Ex": "RdBu",
            "Ey": "RdBu",
            "Ez": "RdBu",
            "Hx": "RdBu",
            "Hy": "RdBu",
            "Hz": "RdBu",
            "E": "Blues",
            "H": "Blues",
            "n": "Greys",
        }

        # Create plots
        if axes in ["xz", "zx", "yz", "zy"]:

            # Underlay the geometry
            show = ax if ax else plt
            if show_geometry:
                show.imshow(
                    np.real(n[::-1]),
                    extent=[np.real(zn[0]), np.real(zn[-1]), np.real(yn[0]), np.real(yn[-1])],
                    cmap=cmap_lookup["n"],
                )
            vmin, vmax = (np.min(field.real), np.max(field.real))
            alpha = 1 if not show_geometry else 0.85

            # Plot sources
            if show_sources:
                srcs = self.get_source_visual(np.real(y[0]), np.real(y[-1]))
                for srcx, srcy in srcs:
                    plt.plot(srcx, srcy, color="red", linewidth=2)

            # Plot xy monitors
            if show_xy_monitors:
                xy_monitors = self.get_xy_monitor_visual(np.real(y[0]), np.real(y[-1]))
                for locx, locy in xy_monitors:
                    plt.plot(locx, locy, color="blue", linewidth=2)

            im = show.imshow(
                np.real(field[::-1]),
                extent=[np.real(z[0]), np.real(z[-1]), np.real(y[0]), np.real(y[-1])],
                cmap=cmap_lookup[component],
                alpha=alpha,
                vmin=vmin,
                vmax=vmax,
            )

            # Assign labels
            if not ax:
                plt.xlabel(axes[1])
                plt.ylabel(axes[0])
                plt.title(component)
            else:
                ax.set_xlabel(axes[1])
                ax.set_ylabel(axes[0])
                ax.set_title(component)

        # xy fields
        else:
            if ax:
                im = ax.imshow(
                    np.rot90(np.real(field)),
                    extent=[y[0], y[-1], z[0], z[-1]],
                    cmap=cmap_lookup[component],
                )
                ax.set_xlabel(axes[0])
                ax.set_ylabel(axes[1])
                ax.set_title(component)
            else:
                im = plt.imshow(
                    np.rot90(np.real(field)),
                    extent=[y[0], y[-1], z[0], z[-1]],
                    cmap=cmap_lookup[component],
                )
                plt.xlabel(axes[0])
                plt.ylabel(axes[1])
                plt.title(component)

        return im

    def __getitem__(self, subscript):
        return self.field[subscript]

    def __setitem__(self, subscript, item):
        self.field[subscript] = item

    def __delitem__(self, subscript):
        del self.field[subscript]
