"""Reconstruct the issue #12 provider under the legacy environment."""
import numpy as np
from emepy import MSEMpy, vertices_to_n


def rib(width, count, slab):
    x = np.linspace(-1.5, 1.5, 101)
    y = np.linspace(-.5, 2., 101)
    X,Y = np.meshgrid(x[:-1]+.015, y[:-1]+.0125, indexing="ij")
    u = width/2
    poly = [(-1.5,0),(-1.5,slab),(-u,slab),(-u,1.5),(u,1.5),(u,slab),(1.5,slab),(1.5,0)]
    n = vertices_to_n(poly,x,y,False,3.4,1.4)
    n[~(((Y<=slab+.2)|(abs(X)<=u+.1)) & (Y<=1.7))] = 1
    return MSEMpy(wl=1.,x=x[:-1],y=y[:-1],n=n+0j,num_modes=count,subpixel=False,core_index=np.nan)
