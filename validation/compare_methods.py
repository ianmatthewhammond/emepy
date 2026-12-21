"""Power and reciprocity diagnostics on the same fields for three raw closures."""
from pathlib import Path
import sys,json
from types import SimpleNamespace
import numpy as np
from ribs import stock
from emepy.scattering import junction


def inspect(label, groups):
    for method in ("admittance", "dual", "balanced"):
        results=[junction(a,b, method=method, diagnostics=True) for a,b in zip(groups,groups[1:])]
        s=results[0][0]
        n=len(groups[0])
        print(json.dumps(dict(case=label, method=method, gain=max(d['propagation_gain'] for s,d in results),
                              measured=max(d['flux_gain'] for s,d in results),
                              fitted_reciprocity=max(d['fitted_reciprocity_error'] for s,d in results),
                              magnitudes=abs(s[n:,:n].diagonal()[:2]).tolist())),flush=True)


if __name__ == "__main__":
    root=Path(sys.argv[1])
    for slab,n in ((.1,4),(.1,12),(.2,2)):
        inspect(f"rib_{slab}_{n}", [stock(root,slab,n,side) for side in range(2)])
    for path in map(Path, sys.argv[2:]):
        data=dict(np.load(path))
        groups=[]
        for i in range(data["lengths"].shape[1]):
            groups.append([SimpleNamespace(x=data[f"x{i}"], y=data[f"y{i}"], neff=neff,
                                         **{k:data[f"{k}{i}"][j] for k in ("Ex","Ey","Hx","Hy")})
                           for j, neff in enumerate(data[f"neff{i}"])])
        inspect(path.stem,groups)
