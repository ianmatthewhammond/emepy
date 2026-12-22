# EMEPy 1.2.3 Eigenmode Expansion Tool for Python

<p align="center">
    <img src="docs/images/logo.png" alt="drawing" width="500"/>
</p>



### An open source tool for simulating EM fields in python using the Eigenmode Expansion Method (EME). Employs neural networks as a means for accelerating the cross sectional field profile generation process.

## Installation

Clone the repo

    git clone git@github.com:BYUCamachoLab/emepy.git

Install the development version of emepy using pip:

    pip install -e .

Or collect the most recent publication to pip

    pip install emepy

EMEPy needs Python 3.11 or newer. Optional features have their own extras:

| Extra | Adds |
| --- | --- |
| `emepy[ann]` | Neural network mode solver (PyTorch, scikit-learn) |
| `emepy[layout]` | gdsfactory components |
| `emepy[jax]` | JAX functions with gradients |
| `emepy[sax]` | Circuits with SAX |
| `emepy[simphony]` | Circuits with Simphony. Pins an older SAX, so do not combine it with `sax` |
| `emepy[mcp]` | Tools for agents over the Model Context Protocol |
| `emepy[mpi]` | Parallel mode solving |
| `emepy[tidy3d]` | Tidy3D mode solver |
| `emepy[test]` | Test suite |

## A first device

```python
from emepy import CrossSection, Device

strip = lambda width: CrossSection.strip(width, 0.22, core=3.48, clad=1.44)
device = Device([strip(0.46), strip(0.54), strip(0.46)], [0.159], wavelength=1.55)
result = device.solve(excitation="te0")
print(result.power(), result.uncertainty)
```

| To | Read |
| --- | --- |
| Describe and solve a device | [Devices](docs/devices.md) |
| Solve bends | [Bends](docs/bends.md) |
| Solve gratings | [Gratings](docs/gratings.md) |
| Solve a gdsfactory component | [Layouts](docs/layout.md) |
| Build your own solver from blocks | [Graphs](docs/graphs.md) |
| Optimize a design, or use JAX, SAX or Simphony | [Gradients and circuits](docs/gradients.md) |
| Let an agent run simulations | [Agents](docs/agents.md) |
| Work with modes, monitors and periodic stacks | [Numerics](docs/numerics.md) |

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
