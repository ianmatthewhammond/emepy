"""Additional C1 probe. Use common cell edges at each silicon boundary."""
import json
import numpy as np
from emepy import Layer, EME, MSEMpy


def axis(half, scale):
    inner = np.linspace(0, half, int(round(half*100))*scale+1)
    dx = .01/scale
    steps = np.minimum(dx*1.13**np.arange(100), .05)
    outer = half + steps.cumsum()
    halfaxis = np.r_[inner,outer[outer<1.24],1.25]
    return np.r_[-halfaxis[:0:-1],halfaxis]


def evaluate(scale, wl):
    x,y=axis(.27,scale),axis(.11,scale)
    layers = [Layer(MSEMpy(wl,w,.22,x=x,y=y),1,wl,.159) for w in (.46,.54)]
    e=EME(layers,num_periods=50)
    powers={}
    for method in ("admittance","dual","balanced"):
        e.method=method
        s=e.propagate().s_parameters()[0]
        powers[method]=[float(abs(s[1,0])**2),float(abs(s[0,0])**2),e.flux_gain]
    print(json.dumps(dict(wl=wl,step_nm=10/scale,shape=[len(x),len(y)],
                          neff=[float(l.modes[0].neff.real) for l in e.activated_layers[0]],
                          powers=powers)),flush=True)


if __name__=="__main__":
    for scale in (1,2,3):
        for wl in (1.55,1.5,1.6):
            evaluate(scale,wl)
