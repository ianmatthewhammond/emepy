"""Issue #12. python validation/ribs.py STOCK_FIXTURES RESULTS REFERENCE_DIR"""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.linalg import block_diag
from scipy.integrate import trapezoid

from emepy import Mode, MSEMpy, Layer, EME
from emepy.scattering import junction, flux_gain, flux_gram


def stock(path, slab, k, side):
    with np.load(path / f"{slab}_{k}_{side}_active.npz") as z:
        fields = {name: z[name] for name in ("Ex","Ey","Ez","Hx","Hy","Hz","neff")}
        x, y, n = z["x"], z["y"], z["n"]
        return [Mode(x, y, 1., n=n, **{name: v[i] for name, v in fields.items()})
                for i in range(len(fields["neff"]))]


def rib(width, count, slab):
    # Reconstruct the 100 x 100 material samples from the reporter's polygon.
    from emepy import vertices_to_n
    x, y = np.linspace(-1.5, 1.5, 101), np.linspace(-.5, 2., 101)
    X, Y = np.meshgrid(x[:-1]+.015, y[:-1]+.0125, indexing="ij")
    u = width/2
    n = vertices_to_n([(-1.5,0),(-1.5,slab),(-u,slab),(-u,1.5),(u,1.5),(u,slab),
                       (1.5,slab),(1.5,0)], x, y, False, 3.4, 1.4)
    n[~(((Y<=slab+.2)|(abs(X)<=u+.1)) & (Y<=1.7))] = 1
    return MSEMpy(wl=1., x=x[:-1], y=y[:-1], n=n, num_modes=count, subpixel=False)


def flux(modes, c):
    def field(name):
        return sum(v*getattr(m,name) for v,m in zip(c,modes))
    f = field("Ex")*field("Hy").conj() - field("Ey")*field("Hx").conj()
    return float(trapezoid(trapezoid(f.real, modes[0].y), modes[0].x))


def measure(left, right, label, dest, method="admittance"):
    n = len(left)
    s, d = junction(left, right, diagnostics=True, method=method)
    phase = np.exp(2j*np.pi*np.array([2*m.neff for m in left]+[m.neff for m in right]))
    device = phase[:,None]*s*phase
    power = flux(left, s[:n,0]) + flux(right, s[n:,0])
    # Historical diagnostic for comparison only. Never applied to the simulation.
    u, v, vh = np.linalg.svd(s)
    edited = (u * np.where(v>1,1/np.maximum(v,1),v)) @ vh
    np.savez(dest/f"{label}.npz", raw=s, device=device, gram=d["gram"], edited=edited,
             overlap=d["overlap"], e=d["e_residual"], h=d["h_residual"])
    result = dict(label=label, n=n, max=float(abs(s).max()), gain=d["flux_gain"], model_gain=d["propagation_gain"],
                  device_gain=flux_gain(device, d["gram"]), flux=power, rank=d["rank"],
                  condition=d["condition"], singular=d["singular"].tolist(), matches=d["matches"],
                  h_adjustment=d["h_adjustment"], reciprocity=d["reciprocity_error"],
                  e=d["e_residual"][:2].tolist(), h=d["h_residual"][:2].tolist(),
                  through=abs(s[n:, :n].diagonal()[:2]).tolist(), edit=float(np.linalg.norm(s-edited)))
    print(json.dumps(result), flush=True)


def main(src, dest, refs):
    dest.mkdir(exist_ok=True)
    for path in sorted(src.glob("*_stock.npy")):
        slab, k, _ = path.stem.split("_")
        if slab == "0":
            continue
        pair = [stock(src, slab, int(k), side) for side in range(2)]
        measure(*pair, f"original_grid_{slab}_{k}", dest)
        if k == "12" and slab == "0.1":
            for j in (2,3,4,5,6,8,10,12):
                measure(pair[0][:j],pair[1][:j],f"prefix_{j}",dest)
        if int(k) in (2,3,4,6):
            for method in ("projection", "least_squares"):
                measure(*pair, f"{method}_{slab}_{k}", dest, method)
    for path in sorted(refs.glob("*.npy")):
        s = np.load(path).squeeze()
        print(json.dumps(dict(label=path.stem,through=abs(s[2:,:2].diagonal()).tolist())), flush=True)
    for slab, count in ((.2,2),(.1,16)):
        eme = EME([Layer(rib(w,count,slab),count,1.,length) for w,length in ((.8,2.),(1.,1.))])
        eme.solve_modes()
        a,b=eme.activated_layers[0]
        for j in ([2] if slab == .2 else [2,3,4,5,6,8,10,12,16]):
            measure(a.modes[:j],b.modes[:j],f"modern_{slab}_{j}",dest)


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
