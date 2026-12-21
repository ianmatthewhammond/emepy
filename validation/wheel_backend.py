"""Compare raw staggered modes across two environments on an asymmetric guide."""

import argparse
import json
import platform
from importlib import import_module
from pathlib import Path

import numpy as np


def epsilon(x, y):
    core = (abs(x[:, None] - 0.052) < 0.25) & (abs(y[None, :] + 0.02) < 0.115)
    return np.where(core, 3.45**2, 1.45**2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["legacy", "compare"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    legacy = args.action == "legacy"
    module = "EMpy_gpu" if legacy else "EMpy"
    solver = import_module(module + ".modesolvers.FD").VFDModeSolver
    x = np.linspace(-1.2, 1.2, 49)
    y = np.linspace(-0.85, 0.85, 35)
    for boundary in ("0000", "S0A0"):
        modes = solver(1.55, x, y, epsilon, boundary).solve(2, 1e-10).modes
        for index, mode in enumerate(modes):
            path = args.directory / f"{boundary}-{index}.npz"
            fields = {key: getattr(mode, key) for key in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")}
            if legacy:
                np.savez(path, neff=mode.neff, **fields)
                continue
            with np.load(path) as baseline:
                error = abs(mode.neff - baseline["neff"])
                residuals = {}
                for name, field in fields.items():
                    ref = baseline[name]
                    assert field.shape == ref.shape
                    # Compare component shapes independently of complex gauge and amplitude.
                    correlation = abs(np.vdot(field, ref)) / np.linalg.norm(field) / np.linalg.norm(ref)
                    residuals[name] = float(abs(1 - correlation))
            print(json.dumps(dict(python=platform.python_version(), boundary=boundary,
                                  mode=index, neff=float(mode.neff.real),
                                  neff_error=float(error), correlation_errors=residuals)))
            assert error < 1e-9 and max(residuals.values()) < 1e-9


if __name__ == "__main__":
    main()
