"""Run in the MEOW environment after the unmodified tests. See docs/layout.md."""
import argparse
import importlib.util
from pathlib import Path
from unittest.mock import patch

import meow as mw
import numpy as np
from meow.eme.interface import overlap_matrix


def export(tests, name, output):
    # Reuse the exact pinned fixture setup and sweep, including mode ordering.
    data = {}
    lengths, raw, default = [], [], []
    simulate = mw.compute_s_matrix

    def capture(*, modes, cell_lengths=None, **kwargs):
        if cell_lengths is None:  # unswept sanity check for the coupler
            return simulate(modes=modes, **kwargs)
        if not lengths:
            for i, group in enumerate(modes):
                data[f"neff{i}"] = np.array([m.neff for m in group])
                for field in ["Ex", "Ey", "Hx", "Hy"]:
                    data[f"{field}{i}"] = np.stack([getattr(m, field) for m in group])
                data[f"x{i}"], data[f"y{i}"] = group[0].mesh.x_, group[0].mesh.y_
                data[f"self{i}"] = overlap_matrix(group, group, mw.inner_product)
                if i:
                    left = modes[i-1]
                    data[f"lr{i}"] = overlap_matrix(left, group, mw.inner_product)
                    data[f"rl{i}"] = overlap_matrix(group, left, mw.inner_product)
            capture.raw = mw.compute_interface_s_matrices(
                modes, passivity_method="none", enforce_reciprocity=False
            )
            capture.default = mw.compute_interface_s_matrices(modes)
            for i in range(1, len(modes)):
                for label, blocks in [('raw', capture.raw), ('default', capture.default)]:
                    data[f"{label}{i}"] = blocks[f"i_{i-1}_{i}"][0]
        lengths.append(cell_lengths)
        result = simulate(modes=modes, cell_lengths=cell_lengths,
                          interfaces_fn=lambda _: capture.default)
        default.append(result[0])
        raw.append(simulate(modes=modes, cell_lengths=cell_lengths,
                            interfaces_fn=lambda _: capture.raw)[0])
        return result

    with patch.object(mw, "compute_s_matrix", capture):
        try:
            getattr(tests, f"test_{name}_matches_tidy3d")()
        except AssertionError as exc:
            if "Max difference" not in str(exc):
                raise
            print(exc)
    expected = 45 if name == 'taper' else 100
    assert len(lengths) == expected
    np.savez(output / name, lengths=lengths, raw=raw, default=default,
             wavelength=tests.env.wl, **data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("name", choices=["evanescent_coupler", "mmi", "taper"])
    parser.add_argument("--output", type=Path, default=Path.cwd())
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location(
        "tests", args.source / "src/tests/test_results_match.py"
    )
    tests = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tests)
    export(tests, args.name, args.output)
