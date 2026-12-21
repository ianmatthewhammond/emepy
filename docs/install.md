# CPU installation

The wheel matrix targets Linux with CPython 3.11 and 3.12. From a checkout, run the following in a fresh environment, choosing the lock for your interpreter.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -c requirements-cpu-3.11.txt '.[test]'
python -m pip check
OPENBLAS_NUM_THREADS=1 python -m pytest
```

To build both an sdist and its wheel and run the CPU suite from outside the checkout, install uv and run the applicable command. Pass `--smoke-only` after the version for the dependency, import and single-guide checks alone. Set `WHEEL_OUT` to an absolute directory to retain the archives.

```sh
bash validation/wheel.sh 3.11
bash validation/wheel.sh 3.12
```

Regenerate the version pins with `uv pip compile --extra test --python 3.11 pyproject.toml -o requirements-cpu-3.11.txt` and repeat for 3.12. The pins cover runtime and CPU tests. Build tools are resolved separately.

## Solver compatibility

MSEMpy uses ElectroMagneticPython 3.0.2. The backend imports Matplotlib when solving and declares it as a dependency. Importing the CPU classes defers both imports. The plot extra makes this plotting dependency explicit. Use `MPLBACKEND=Agg` for headless runs. The layout extra installs gdsfactory. The ann, mpi and tidy3d extras provide dependencies for optional code paths outside this wheel test. Lumerical requires the vendor's own lumapi installation.

Use micrometers for wavelength and lengths. The first array axis is x. The second is y. The operator samples permittivity at cell centers. The public mode interpolates the centered electric fields onto the magnetic nodes, extending edge values over the last half cell. CPU PML now raises an error because it was silently ignored. For custom permittivity, supply a callable accepting two coordinate vectors and returning a scalar permittivity grid with shape `(len(x), len(y))`.

The legacy lock is for a **separate** CPython 3.11 environment running the stock checkout or recording the raw backend baseline. Keep it separate from the current package. The comparison uses the same analytic permittivity on both sides, avoiding changes in geometry interpolation. It checks two propagation indices and all six component shapes per mode with two boundary settings. Absolute correlation removes arbitrary eigenvector phase and normalization.

```sh
python3.11 -m venv .legacy
.legacy/bin/python -m pip install -r requirements-legacy-3.11.txt
.legacy/bin/python validation/wheel_backend.py legacy /tmp/emepy-baseline
.venv/bin/python validation/wheel_backend.py compare /tmp/emepy-baseline
```
