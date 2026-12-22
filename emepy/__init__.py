"""Eigenmode expansion in Python. Public names load on first use."""

from importlib import import_module

from emepy._version import __version__

__author__ = "Ian Hammond"
__credits__ = "BYU CamachoLab"

_PUBLIC = {
    "bends": "arc euler",
    "device": "Device Port Result",
    "graph": "Graph Operation Ref catalog",
    "sections": "Block CrossSection PixelSection",
    "vector": "Rectangle Vector",
    "spectral": "Strip",
    "eme": "EME am_master",
    "mode": "EigenMode Mode Mode1D",
    "fd": "MSEMpy MSTidy3D ModeSolver ModeSolver1D",
    "models": (
        "Model Pin Layer ActivatedLayer ModelTools InterfaceSingleMode "
        "InterfaceMultiMode"
    ),
    "materials": "Si SiO2",
    "monitors": "Monitor",
    "source": "Source",
    "tools": (
        "get_epsfunc get_isotropic_epsfunc rectangle_to_n circle_to_n vertices_to_n "
        "polygon_to_n_2D create_polygon interp interp1d interp2d into_chunks from_chunks"
    ),
    "lumerical": "LumEME MSLumerical MSLumerical1D",
}
_MODULES = {name: module for module, names in _PUBLIC.items() for name in names.split()}
__all__ = list(_MODULES)


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{_MODULES[name]}"), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
