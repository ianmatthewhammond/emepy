"""Convergence probes for a 50-period silicon grating. Write CSV to stdout."""
from time import perf_counter
import numpy as np
from emepy import EME, Layer, MSEMpy


def cascade(a, b):
    """Independent simultaneous solve for the two counterpropagating internal waves."""
    n = len(a)//2
    i = np.eye(n)
    z = np.zeros_like(i)
    mat = np.block([[i, -a[n:,n:]], [-b[:n,:n], i]])
    waves = np.linalg.solve(mat, np.block([[a[n:,:n],z],[z,b[:n,n:]]]))
    return np.block([[a[:n,:n],z],[z,b[n:,n:]]]) + np.block([[z,a[:n,n:]],[b[n:,:n],z]]) @ waves


def grating(wl, mesh, span, count):
    layers = [Layer(MSEMpy(wl, w, .22, mesh=mesh, num_modes=count, cladding_width=span,
                            cladding_thickness=span), count, wl, .159) for w in (.46, .54)]
    eme = EME(layers, num_periods=50)
    s = eme.s_parameters()[0]
    cell = eme.parts[0].s_params[0]
    for part in eme.parts[1:]:
        cell = cascade(cell, part.s_params[0])
    ref = cell.copy()
    for _ in range(49):
        ref = cascade(cascade(ref, eme.return_join.s_params[0]), cell)
    return abs(s[count,0])**2, abs(s[0,0])**2, np.max(abs(s-ref)), np.linalg.norm(s,2)**2


if __name__ == "__main__":
    print("test,wl,mesh,span,count,T,R,error,sigma_squared,seconds", flush=True)
    jobs = [("spectrum", w, 96, 2.5, 1) for w in np.linspace(1.50,1.60,41)]
    for w in (1.50,1.55,1.60):
        jobs.extend(("mesh",w,m,2.5,1) for m in (64,96,128,160))
        jobs.extend(("box",w,1+40*k,k,1) for k in (2,2.5,3,3.5))
        jobs.extend(("basis",w,96,2.5,k) for k in (1,2,4,6,8))
    cache = {}
    for label,wl,m,span,k in jobs:
        start=perf_counter()
        key = wl,int(m),span,k
        if key not in cache:
            cache[key]=grating(*key)
        print(label,*key,*cache[key],perf_counter()-start,sep=",",flush=True)
