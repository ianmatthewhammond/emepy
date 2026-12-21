"""Single-thread latency and operation counts. Set BLAS thread env before launch."""
import json
import resource
from time import perf_counter
import numpy as np
from emepy import EME, Layer, MSEMpy, rectangle_to_n
from emepy.scattering import junction


def measure(f):
    f()
    samples=[]
    for _ in range(5):
        start=perf_counter()
        f()
        samples.append(perf_counter()-start)
    return dict(median=np.median(samples),low=min(samples),high=max(samples))


def device(periods=20):
    return EME([Layer(MSEMpy(1.55,w,.22,mesh=48),1,1.55,.159) for w in (.46,.54)],periods)


def run():
    eme=device()
    def cold():
        d=device()
        d.propagate()
    timings={"construction":measure(device),"cold_total":measure(cold)}
    def modes():
        eme.cache.entries.clear()
        eme.solve_modes()
    timings["modes"]=measure(modes)
    timings["junction"]=measure(eme.propagate_layers)
    timings["cascade"]=measure(eme.build_network)
    timings["reuse"]=measure(eme.propagate)
    eme.add_monitor("xz",components=["Hy"],mesh_z=20)
    eme.propagate()
    timings["fields"]=measure(eme.field_propagate)
    x = np.linspace(-1.25,1.25,128)
    timings["rectangle"]=measure(lambda:rectangle_to_n((0,0),.46,.22,x,x))
    costs={}
    for p in (1,2,5,10,20,50,1000):
        eme.num_periods=p
        eme.build_network()
        costs[p]=eme.period_products
    print(json.dumps(dict(seconds=timings,stars=costs,peak_rss_kib=resource.getrusage(0).ru_maxrss)),flush=True)

    # Same projected equations and both incidence directions. Compare a
    # scalar quadrature loop with vectorized products on the exact same modes.
    modes=[]
    for width in (.8,.9):
        layer=Layer(MSEMpy(1.55,width,.22,mesh=64,num_modes=8),8,1.55,.159)
        modes.append(layer.activate_layer()[0][0].modes)

    def scalar():
        def incidence(left,right):
            def d(a,b):
                return np.array([[i.inner_product(j) for j in b] for i in a])
            self_d=d(left,left)
            f=np.linalg.solve(self_d.T,d(right,left).T)
            g=np.linalg.solve(self_d.conj(),d(left,right).conj())
            t=np.linalg.lstsq(f+g,2*np.eye(len(left)),rcond=1e-10)[0]
            return np.vstack(((f-g)@t/2,t))
        return np.column_stack((incidence(*modes), np.roll(incidence(*modes[::-1]),8,axis=0)))

    def vector():
        return junction(*modes,method="projection")
    error=float(abs(scalar()-vector()).max())
    np.testing.assert_allclose(scalar(),vector(),rtol=1e-9,atol=1e-9)
    print(json.dumps(dict(scalar=measure(scalar),vector=measure(vector),admittance=measure(lambda:junction(*modes)),
                          max_difference=error,peak_rss_kib=resource.getrusage(0).ru_maxrss)),flush=True)


if __name__ == "__main__":
    run()
