"""Rebuild the material arrays from attachments 9664040 and 9798364.
Keep only port data, without the multi-gigabyte plot volumes.
"""
import gc
import json
from time import perf_counter
import resource
import sys

import numpy as np
from scipy.linalg import block_diag
from emepy import EME, MSEMpy, Layer, rectangle_to_n
from emepy.scattering import flux_gram, flux_gain


def sections(issue, mesh, count):
    x = np.linspace(-2, 2, mesh)
    if issue == 33:
        for two, length in [(False,3),(True,12),(False,15)]:
            w = np.abs(x) if two else x
            n = np.where((.2<=w)&(w<=.2+.55), 3.47, 1.444)
            solver = MSEMpy(wl=1.55, x=x, y=x, thickness=.22, cladding_index=1.444, n=n,
                            subpixel=False, num_modes=count)
            yield Layer(solver, count, 1.55, length)
    elif issue == 35:
        mid = (x[1:]+x[:-1])/2
        for i,l in [(0,3)]+[(j,.2) for j in range(7)]+[(6,2)]+[(j,.2) for j in reversed(range(7))]+[(0,3)]:
            n = rectangle_to_n((i*.1,0),.55,.22,x,x,True,3.47,1.444)
            yield Layer(MSEMpy(wl=1.55,n=n,x=mid,y=mid,num_modes=count),count,1.55,l)


def run(issue, mesh, count):
    start=perf_counter()
    eme=EME(list(sections(issue, mesh, count)))
    s=eme.s_parameters()[0]
    a,b = eme.activated_layers[0][0],eme.activated_layers[0][-1]
    gl, gr = flux_gram(a.modes), flux_gram(b.modes)
    k = 1 if issue==33 else count
    l, r = s[:count,k], s[count:,k]
    print(json.dumps(dict(issue=issue,mesh=mesh,count=count,mode=k%count,
                          neff=[float(m.neff.real) for m in a.modes[:2]],
                          te=[float(m.TE_polarization_fraction().real) for m in a.modes[:2]],
                          left=float((l.conj()@gl@l).real),right=float((r.conj()@gr@r).real),
                          gain=flux_gain(s,block_diag(gl,gr)), propagation_gain=eme.propagation_gain, peak_rss_kib=resource.getrusage(0).ru_maxrss,
                          seconds=perf_counter()-start)),flush=True)


if __name__=="__main__":
    for job in sys.argv[1:]:
        run(*map(int,job.split(",")))
        gc.collect()
