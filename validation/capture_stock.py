"""Run against the unmodified checkout with the legacy lock and stock source on PYTHONPATH."""
from pathlib import Path
import sys
import numpy as np
from stock_geometry import rib
from emepy import MSEMpy, ModelTools, InterfaceMultiMode
from emepy import ActivatedLayer

root = Path(sys.argv[1])
root.mkdir(exist_ok=True)
for slab, counts in [(0.1, [2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24]), (0.2, [2, 12]), (0, [1, 3])]:
    for count in counts:
        layers = []
        for side, width in enumerate((.8, 1.) if slab else (.46, .54)):
            solver = rib(width, count, slab) if slab else MSEMpy(1.55, width, .22, mesh=128, num_modes=count)
            solver.solve()
            raw = [solver.get_mode(i) for i in range(count)]
            keep = [not m.check_spurious() for m in raw]
            layer = ActivatedLayer(ModelTools.purge_spurious(raw), solver.wl, [2., 1.][side] if slab else .159)
            layers.append(layer)
            for name, modes in [('raw',raw),('active',layer.modes)]:
                np.savez_compressed(root/f'{slab}_{count}_{side}_{name}.npz', keep=keep, x=raw[0].x,y=raw[0].y,
                        n=raw[0].n, wl=solver.wl, length=layer.length, incident=np.eye(count)[0],
                        **{attr: np.array([getattr(m, attr) for m in modes]) for attr in ('neff','Ex','Ey','Ez','Hx','Hy','Hz')})
        s = InterfaceMultiMode(*layers).s_parameters()[0]
        np.save(root/f'{slab}_{count}_stock.npy',s)
        print(slab,count,abs(s).max(),np.linalg.norm(s[:,0])**2,flush=True)
