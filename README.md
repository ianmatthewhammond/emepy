# EMEPy · eigenmode expansion in Python

This local development version targets CPU simulation of lossless dielectric
waveguides with propagating modes. The junction models are experimental.
Gratings and short tapers in particular need independent convergence checks.

- [Run a robust TE mode converter study](docs/robust.md)
- [Run agentic autodesign and inspect the optimization record](docs/autodesign.md)
- [Design an asymmetric mode converter](docs/search.md)
- [Audit interface power and compare a legacy device with Vector](docs/vector_audit.md)
- [Build and rewrite typed photonics graphs](docs/graphs.md)
- [Reuse a scattering graph for diffraction and inspect a time-stepping loop](docs/bridge.md)
- [Simulate open vector sections and permittivity maps](docs/vector.md)
- [Differentiate complex circuits and pixel designs with JAX](docs/differentiable.md)
- [Install and test the CPU wheel](docs/install.md)
- [Run a device and inspect flux and interface diagnostics](docs/numerics.md)
- [Optimize a taper, differentiate a mode or inspect a periodic network gradient](docs/adjoints.md)
- [Read the validation results and limitations](docs/validation.md)
- [Use modern Simphony with an EME device or its individual sections](docs/simphony.md)
- [Import a gdsfactory straight or taper and export SAX ports](docs/layout.md)

Install the current checkout with `python -m pip install -e '.[test]'`.
Run `bash validation/run.sh` with uv for isolated Python 3.11 and 3.12
wheel builds and tests. Public releases and the older examples below may
use the earlier Simphony API.

## Docs

Read the docs [here](https://emepy.readthedocs.io/en/latest/).

## ANN Models

Optionally, the user can download and use our neural networks for fundamental TE generation.

The neural network models can be found [here](https://byu.box.com/s/xtpp2h8vfwp4l07wdl5559j3vnip5cqj). Simply download the three folders (Hy_chunks, Hx_chunks, neff_pickle) and place them under path/to/repo/emepy/models/ 

This will look like:

    .../emepy/emepy/models/Hy_chunks/
    .../emepy/emepy/models/Hx_chunks/
    .../emepy/emepy/models/neff_pickle/

## BibTeX citation
```
@article{emepy,
    author = {Ian M. Hammond and Alec M. Hammond and Ryan M. Camacho},
    journal = {Opt. Lett.},
    number = {6},
    pages = {1383--1386},
    publisher = {OSA},
    title = {Deep learning-enhanced, open-source eigenmode expansion},
    volume = {47},
    month = {Mar},
    year = {2022},
    doi = {10.1364/OL.443664},
}
``` 
