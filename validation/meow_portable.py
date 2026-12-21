"""CPU-only reference fallback. Run from a scratch dir, never modify pinned source."""
import runpy
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import spsolve


def full_solve(modes, *, cells=None, cell_lengths=None, interfaces_fn=None):
    import meow as mw

    interfaces = (interfaces_fn or mw.compute_interface_s_matrices)(modes)
    blocks, edges, offset = [], [], 0
    # Wire every adjacent pair, including the propagation planes.
    for i, group in enumerate(modes):
        n = len(group)
        if i:
            blocks.append(np.asarray(interfaces[f'i_{i-1}_{i}'][0]))
            offset += len(modes[i-1]) + n
            edges.extend((k-n, k) for k in range(offset, offset+n))
        length = cell_lengths[i] if cell_lengths is not None else cells[i].length
        ports = mw.compute_propagation_s_matrix(group, length)
        prop = np.diag([ports[f'left@{k}', f'right@{k}'] for k in range(n)])
        zero = np.zeros_like(prop)
        blocks.append(np.block([[zero, prop], [prop, zero]]))
        offset += 2*n
        if i+1 < len(modes):
            edges.extend((k-n, k) for k in range(offset, offset+n))
    system = block_diag(*blocks)
    a, b = np.array(edges).T
    u, v = np.r_[a,b], np.r_[b,a]
    public = np.setdiff1d(np.arange(offset), u)
    # Solve incident amplitudes at every internal port simultaneously.
    lhs = np.eye(offset, dtype=complex)
    lhs[u] -= system[v]
    inc = spsolve(csc_matrix(lhs), np.eye(offset)[:, public])
    names = [f'left@{k}' for k in range(len(modes[0]))]
    names.extend(f'right@{k}' for k in range(len(modes[-1])))
    return system[public] @ inc, {p:i for i,p in enumerate(names)}


if __name__ == '__main__':
    source = Path(sys.argv[1])
    temp = Path('portable') / 'meow'
    shutil.copytree(source/'src/meow', temp, dirs_exist_ok=True)
    for path in temp.rglob('*.py'):
        code = path.read_text()
        if 'import sax' in code:
            code = code.replace('import jax.numpy as jnp', 'import numpy as jnp')
            code = code.replace('import sax\n', '')
            code = code.replace('from sax.backends import circuit_backends', '')
            if 'from __future__ import annotations' not in code:
                code = 'from __future__ import annotations\n' + code
            path.write_text(code)
    sys.path.insert(0, str(temp.parent.resolve()))
    import meow
    meow.compute_s_matrix = full_solve
    runpy.run_path(str(Path(__file__).with_name('meow_export.py')), run_name="__main__")
