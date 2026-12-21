"""Exercise SAX separately, e.g. under user-mode CPU emulation."""
import json
import sys
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    path = Path("layout_pairs.json")
    if "--prepare" in sys.argv:
        from emepy.layout import named_s

        results = json.loads(Path(__file__).with_name("layout_results.json").read_text())
        pairs = {}
        for name in ("straight", "taper"):
            case = results[name]
            dense = np.array(case["emepy_S"], dtype=complex)
            ports = {"o1@0": 0, "o2@0": 1}
            pairs[name] = dict(dense=case["emepy_S"], ports=ports,
                               entries=[[a,b,str(v)] for (a,b),v in named_s(dense,ports).items()])
        path.write_text(json.dumps(pairs))
    else:
        import sax

        print("SAX", sax.__version__, flush=True)
        for name, item in json.loads(path.read_text()).items():
            dense = np.array(item["dense"], dtype=complex)
            pairs = {(a,b): complex(v) for a,b,v in item["entries"]}
            restored, ports = sax.sdense(pairs)
            order = [ports[key] for key in item["ports"]]
            recovered = np.asarray(restored)[np.ix_(order, order)]
            print(name, ports, "max error", np.max(abs(recovered-dense)), flush=True)
            np.testing.assert_allclose(recovered, dense, atol=1e-8, rtol=0)
            assert pairs == sax.sdict((dense, item["ports"]))
