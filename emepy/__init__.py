"""Eigenmode expansion in Python. Load each public symbol on demand."""

from importlib import import_module

__version__ = "1.3.0.dev6"
__author__ = "Ian Hammond"
__credits__ = "BYU CamachoLab"

_PUBLIC = {
    "intervals": "IntervalTE",
    "robust": "Mask",
    "blueprint": "Blueprint",
    "element": "ElementTE Experiment Mesh",
    "experiment": "Evaluator Fundamental",
    "autodesign": "Campaign Limits",
    "search": "Search",
    "targets": "ModeTarget",
    "fabrication": "TileRules",
    "vector": "Vector Rectangle PixelSection",
    "graph": "Graph Operation",
    "design": "Taper",
    "planar": "Planar",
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
    value = getattr(import_module(f".{_MODULES[name]}", __name__), name)
    globals()[name] = value
    return value
