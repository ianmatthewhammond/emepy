class Source(object):
    """This class defines mode sources that can be created for monitors"""

    def __init__(self, z: float = None, mode_coeffs: list = None, k=1) -> None:
        """Define an additive modal source. Coefficients must fit the local basis.

        Parameters
        ----------
        z : float
            if defined, the z location to define each mode source (default: None)
        mode_coeffs : list[int]
            if z is non-empty, this list represents the modes used for each source. (default: [])
        k : int
            Positive launches toward +z, zero or negative toward −z.
        """

        self.z = z
        self.mode_coeffs = [] if mode_coeffs is None else list(mode_coeffs)
        self.k = k > 0

    def get_label(self) -> str:
        """Returns a string that represents the source"""
        k = "+" if self.k else "-"
        return "{}{}".format(k, self.z)

    def match_label(self, label: str) -> bool:
        """Sees if the provided label matches the current Source object's and returns True if so

        Parameters
        ----------
        label : str
            the label to compare

        Returns
        -------
        bool
            True if label matches self

        """
        return label == self.get_label()

    def __str__(self):
        return self.get_label()
