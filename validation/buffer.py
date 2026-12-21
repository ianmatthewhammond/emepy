"""Replay #12 with fixed FD eigenvectors to isolate mode cutoff and buffering."""
import json
from pathlib import Path
import sys
import numpy as np
from emepy import EME, Layer
from ribs import stock


class Saved:
    def __init__(self, modes):
        self.modes = modes
        self.num_modes = len(modes)

    def solve(self):
        return self

    def get_mode(self, i):
        return self.modes[i]


def run(path):
    solvers = [Saved(stock(path, .1, 24, j)) for j in range(2)]
    for k in (2,3,4,5,6,8,10,12):
        for total in sorted({k,12,16,20,24}):
            e=EME([Layer(a,k,1.,length) for a,length in zip(solvers,[2,1])],
                  mode_buffer=total-k,require_partner=True)
            try:
                s=e.s_parameters()[0]
            except ValueError as exc:
                if "Missing modal partners" not in str(exc):
                    raise
                record=dict(accepted=False,error=str(exc))
            else:
                d=e.diagnostics[0]
                record=dict(accepted=True,measured=e.flux_gain,model=e.propagation_gain,
                            through=float(abs(s[k,0])),through_power=float(abs(s[k,0])**2),
                            E=float(d["e_residual"][0]),H=float(d["h_residual"][0]))
            print(json.dumps(dict(k=k,total=total,**record)),flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
