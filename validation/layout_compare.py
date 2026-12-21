"""Two-port gplugins and EMEPy comparison at a common wavelength."""
import argparse
import json
import sys
from types import SimpleNamespace
from scipy.interpolate import RegularGridInterpolator
from pathlib import Path

import gdsfactory as gf
import numpy as np
from gdsfactory.technology import LayerStack

from emepy.eme import EME
from emepy.scattering import traces
from emepy.layout import from_component


def external_backend(portable):
    if portable:
        # Use the portable MEOW tree made by meow_portable.py. Only load the
        # gplugins geometry and eigenmode provider. SAX is unavailable here.
        from meow_portable import full_solve

        sys.path.insert(0, str(Path("portable").resolve()))
        src = Path("gplugins/gplugins/meow/meow_eme.py").read_text()
        scratch = Path("portable/plugin.py")
        scratch.write_text("from __future__ import annotations\n" + src.replace("import sax\n", ""))
        from plugin import MEOW

        return MEOW, full_solve
    from gplugins.meow import MEOW
    from gplugins.meow.meow_eme import _compute_s_matrix
    return MEOW, _compute_s_matrix


def fields(local, remote):
    # Use the MEOW cell centers, with the core centered in EMEPy.
    x, y = remote.mesh.x_, remote.mesh.y_ - 0.11
    remote = remote.interpolate("Hz")
    points = np.meshgrid(x, y, indexing="ij")
    components = ("Ex","Ey","Hx","Hy")
    a = SimpleNamespace(x=x, y=y, **{
        key: RegularGridInterpolator((local.x, local.y), getattr(local, key))(tuple(points))
        for key in components
    })
    b = SimpleNamespace(x=x, y=y, **{key:getattr(remote,key) for key in components})
    e, h = traces([a,b])
    # Compare shapes independently of impedance units and remove one common phase.
    result = {"real_flux": (e.conj().T @ h).diagonal().real.tolist()}
    phase = np.exp(-1j * np.angle(np.vdot(e[:,0], e[:,1])))
    result["phase_rad"] = float(np.angle(phase))
    for label, trace in [("E",e), ("H",h)]:
        u,v = (trace / np.linalg.norm(trace, axis=0)).T
        result[label+"_overlap"] = float(np.abs(np.vdot(u,v)))
        result[label+"_residual"] = float(np.linalg.norm(u-phase*v))
    return result


def compare(portable, mesh):
    pdk = gf.gpdk.get_generic_pdk()
    pdk.activate()
    meow, cascade = external_backend(portable)
    indices = {name: float(np.real(pdk.materials_index[name](np.array([1.55]))[0]))
               for name in ("si", "sio2")}
    report = {"mesh": mesh, "indices": indices, "portable": portable}
    for name, c in [("straight", gf.components.straight(length=2, width=0.5)),
                    ("taper", gf.components.taper(length=2, width1=0.5, width2=1))]:
        stack = LayerStack(layers={k:gf.pdk.get_layer_stack().layers[k].model_copy(deep=True)
                                   for k in ("core","clad","box")})
        strip = from_component(c, stack, cells=2, indices=indices, vertical_walls=True)
        # Cover the full simulation window with explicit oxide polygons.
        # The plugin's global wafer handling can otherwise leave air outside
        # the component bounding box. Preserve the longitudinal port planes.
        stack.layers["clad"].thickness = 1.61
        stack.layers["box"].zmin = -1.39
        stack.layers["box"].thickness = 1.39
        device = gf.Component()
        device.add_ref(c)
        device.add_ports(c.ports)
        device.add_polygon([(0,-1.5),(2,-1.5),(2,1.5),(0,1.5)], layer="WAFER")
        ref = meow(component=device, layer_stack=stack, wavelength=1.55, num_modes=1,
                   cell_length=1, resolution_x=mesh, resolution_y=mesh, spacing_x=0,
                   spacing_y=0, center_y=0.11, filepath=Path(f"{name}.npz"))
        ref.compute_all_modes()
        external, _ = cascade(ref.modes_per_cell, cells=ref.cells)
        model = EME(layers=strip.layers(mesh=mesh), quiet=True)
        direct = model.s_parameters()[0]
        local = [section.modes[0].neff.real for section in model.activated_layers[0]]
        rows = model.activated_layers[0]
        if name == "straight":
            rows = rows * len(ref.cells)
        report[name] = {
            "mode_shapes": [fields(row.modes[0], group[0])
                            for row,group in zip(rows,ref.modes_per_cell,strict=True)],
            "background_min": [float(np.min(cs.nx.real)) for cs in ref.css],
            "gplugins_lengths": [float(cell.length) for cell in ref.cells],
            "emepy_sections": strip.sections,
            "gplugins_neff": [float(row[0].neff.real) for row in ref.modes_per_cell],
            "emepy_neff": [float(n) for n in local],
            "gplugins_S": external.astype(str).tolist(),
            "emepy_S": direct.astype(str).tolist(),
            "gplugins_T": float(abs(external[1,0])**2),
            "emepy_T": float(abs(direct[1,0])**2),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--portable", action="store_true")
    parser.add_argument("--mesh", type=int, default=60)
    args = parser.parse_args()
    print(json.dumps(compare(args.portable, args.mesh), indent=2))
