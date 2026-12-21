"""Directional derivative of the complex single-guide transmission vs width.
Exercise Optimization.gradient on material samples independently of the
legacy adjoint routine. Rebuild the direct geometry on a distinct step.
"""
import json
import numpy as np
from emepy import EME, MSEMpy, Layer, rectangle_to_n
from emepy.optimization import Optimization


class Rectangle:
    gradient = Optimization.gradient

    def get_design(self):
        return [self.width]

    def set_design(self, design):
        self.width, = design

    def get_n(self, x, y, z):
        return rectangle_to_n((0,0),self.width,.22,x,y,True,3.45,1.45)[...,None]


def transmission(guide):
    return EME([Layer(guide,1,1.55,.4)]).s_parameters()[0,1,0]


def run():
    x = np.linspace(-1.25,1.25,45)
    y = np.linspace(-1.,1.,39)
    z = np.array([0,.4])
    region = Rectangle()
    region.width = .486
    eps = region.get_n(x,y,z)[...,0]**2
    jac = region.gradient(x,y,z,dp=1e-6)[0,0,:,:,0,0].real
    assert region.width == .486

    def material(delta):
        from scipy.interpolate import RegularGridInterpolator
        a,b = (x[1:]+x[:-1])/2,(y[1:]+y[:-1])/2
        apply = RegularGridInterpolator((a,b),eps+delta*jac,bounds_error=False,fill_value=1.45**2)
        return transmission(MSEMpy(x=x,y=y,epsfunc=lambda u,v: apply((u[:,None],v[None,:]))))

    def geometric(delta):
        return transmission(MSEMpy(width=region.width+delta,thickness=.22,x=x,y=y,
                                    core_index=3.45,cladding_index=1.45))

    d_map = (material(1e-5)-material(-1e-5))/2e-5
    d_geom = (geometric(2e-5)-geometric(-2e-5))/4e-5
    error=abs(d_map-d_geom)/abs(d_geom)
    print(json.dumps(dict(samples=[d_map.real,d_map.imag],geometry=[d_geom.real,d_geom.imag],relative_error=error)))
    assert error < 1e-5


if __name__ == "__main__":
    run()
