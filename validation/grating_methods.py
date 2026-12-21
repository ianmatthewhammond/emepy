"""Hold EMEPy modes fixed while varying only the unresolved-mode treatment."""
import json
from emepy import Layer, EME, MSEMpy


def run(wl,mesh):
    e = EME([Layer(MSEMpy(wl, w,.22,mesh=mesh), 1,wl,.159) for w in (.46,.54)],num_periods=50)
    values={}
    for method in ("admittance","balanced","dual","projection"):
        e.method=method
        s=e.propagate().s_parameters()[0]
        values[method]=dict(T=abs(s[1,0])**2,R=abs(s[0,0])**2,gain=e.flux_gain,
                            one_join_gain=e.diagnostics[0]["flux_gain"])
    print(json.dumps(dict(wl=wl,mesh=mesh,neff=[float(a.modes[0].neff.real) for a in e.activated_layers[0]],
                          values=values)),flush=True)


if __name__=="__main__":
    for mesh in (96,128,160):
        for w in (1.5,1.55,1.6):
            run(w,mesh)
