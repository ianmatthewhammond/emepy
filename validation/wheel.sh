#!/usr/bin/env bash
# Run from any directory. Set UV_OFFLINE=1 to reuse an existing uv cache.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
uv=${UV:-uv}
version=${1:-3.11}
shift || true
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export MPLCONFIGDIR="${EMEPY_MPL_CACHE:-$work/mpl}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$work"
"$uv" venv --python "$version" builder
"$uv" pip install --python builder/bin/python build setuptools wheel
builder/bin/python -m build --no-isolation --outdir "$work/dist" "$root"
sha256sum dist/*
if [[ -n ${WHEEL_OUT:-} ]]; then
    mkdir -p "$WHEEL_OUT"
    cp dist/* "$WHEEL_OUT/"
fi
"$uv" venv --python "$version" cpu
py="$work/cpu/bin/python"
"$uv" pip install --python "$py" dist/*.whl -r "$root/requirements-cpu-$version.txt"
"$uv" pip check --python "$py"
"$py" -I - <<'PY'
from importlib.util import find_spec
from pathlib import Path
import sys

import emepy
import numpy as np
from emepy import EME, MSEMpy, Layer, Monitor, Source

print(sys.version, emepy.__version__, emepy.__file__)
assert Path(emepy.__file__).resolve().is_relative_to(Path(sys.prefix))
for extra in ("simphony", "torch", "tidy3d", "mpi4py", "lumapi", "gdsfactory", "EMpy_gpu"):
    assert find_spec(extra) is None, extra
assert not {"matplotlib.pyplot", "emepy.ann", "emepy.lumerical", "EMpy"} & sys.modules.keys()
eme = EME(quiet=True)
eme.add_layer(Layer(MSEMpy(width=0.5, thickness=0.22, mesh=48), 1, 1.55, 0.8))
eme.propagate()
s = eme.s_parameters()
print("Single guide", s)
assert s.shape == (1, 2, 2)
np.testing.assert_allclose(abs(s[0]), [[0, 1], [1, 0]], atol=1e-8)
PY
if [[ ${1:-} == --smoke-only ]]; then exit 0; fi
"$py" -I -m pytest --import-mode=importlib -p no:cacheprovider "$root/tests" "$@"
