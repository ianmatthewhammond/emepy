"""Run in the portable MEOW environment using the same Si and oxide indices."""
import json
import numpy as np
import meow as mw
from meow_portable import full_solve
from emepy.materials import Si, SiO2


def solve(wl, mesh):
    def rect(n, name, w, h, start, end, order):
        return mw.Structure(material=mw.IndexMaterial(name=name,n=float(n)),
                            geometry=mw.Box(x_min=-w/2,x_max=w/2,y_min=-h/2,y_max=h/2,
                                            z_min=start,z_max=end),mesh_order=order)
    geometry = [rect(SiO2(wl),"cladding",2.5,2.5,0.,.318,2),
                rect(Si(wl),"a",.46,.22,0.,.159,1),rect(Si(wl),"b",.54,.22,.159,.318,1)]
    x = np.linspace(-1.25,1.25,mesh)
    cells = mw.create_cells(structures=geometry,mesh=mw.Mesh2D(x=x,y=x),
                            Ls=np.array([.159,.159]),z_min=0.)
    modes=[mw.compute_modes(cs=mw.CrossSection.from_cell(cell=c,env=mw.Environment(T=20,wl=wl)),
                            num_modes=1) for c in cells]
    result=dict(wl=wl,mesh=mesh,neff=[float(m[0].neff.real) for m in modes])
    for setting,kw in (("default",{}),("raw",dict(passivity_method="none",enforce_reciprocity=False))):
        interfaces=mw.compute_interface_s_matrices(modes+[modes[0]],**kw)
        blocks={f'i_{i}_{i+1}':interfaces[f'i_{i%2}_{i%2+1}'] for i in range(99)}
        s,_=full_solve(modes*50,cell_lengths=[.159]*100,interfaces_fn=lambda _:blocks)
        result[setting]=[float(abs(s[1,0])**2),float(abs(s[0,0])**2)]
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    for w in (1.5,1.55,1.6):
        solve(w,96)
