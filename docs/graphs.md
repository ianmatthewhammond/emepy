# Building a solver from blocks

A graph describes a calculation as data. Each node names a block, the values it reads and its options. Every connection is checked before any solver runs. Recipes convert to JSON, so a program or an agent can write, store, compare and change them.

## A device in four blocks

```python
from emepy import Graph, Ref

g = Graph({"narrow": "width", "wide": "width", "length": "length", "wl": "wavelength"})
g.add("si", "material", "wl", name="si")
g.add("oxide", "material", "wl", name="sio2")
g.add("taper", "linear_strip_taper", "narrow", "wide", "length", slices=20, core=Ref("si"), clad=Ref("oxide"), wavelength=Ref("wl"))
g.add("solved", "solve", "taper", excitation="te0")
g.add("T", "power", "solved")
g.add("quality", "uncertainty", "solved")
g.output("T", "quality")

print(g.run(narrow=0.5, wide=1.0, length=10.0, wl=1.55))
```

`Ref` feeds an option from another value. Here the material indices follow the wavelength. If a graph has a wavelength, every block that needs one must be given it. In JSON it reads `{"$ref": "si"}`.

Ports are named by lead and mode: `left@0` is the lowest mode on the left. Devices with named waveguides, such as layouts, use those names, as in `o1@0`. `power` reads a solved device or a circuit and goes from `left@0` to `right@0` unless told otherwise.

## Finding blocks

`catalog()` describes every block as plain data with its inputs, output, options and defaults. `kinds()` describes the values that connect them.

```python
from emepy.graph import catalog, kinds

catalog(accepts="section")  # blocks that read a cross-section
catalog(accepts="index")  # also finds blocks that take it as an option
catalog(produces="modes")  # every mode solver with a complete basis
```

## Choosing the level of detail

| Level | Blocks | Use it to |
|---|---|---|
| Device | `strip`, `segment`, `linear_strip_taper`, `arc`, `euler_bend`, `repeat_device`, `join`, `reverse_device`, `solve` | Get an answer that checks its own convergence |
| Layout | `component`, `slice_layout`, `solve_layout` | Start from a gdsfactory component by name |
| Modes | `strip_modes`, `vector_modes`, `fd_modes`, `interface`, `guided_interface`, `propagate`, `cascade`, `repeat`, `bloch_modes` | Build a custom solver. You are responsible for convergence |
| Circuit | `result_network`, `cascade`, `repeat`, `ports` | Reuse solved devices as elements |
| Study | `sweep`, `finite_difference_gradient`, `power_gradient`, `loop` | Run another graph many times |

`strip_modes` and `vector_modes` return complete mode sets that `interface` matches exactly. `fd_modes` returns a few modes, and `guided_interface` has to approximate the rest of the light. A graph that connects them the wrong way fails when it is compiled.

Two sections share an edge only if they read the same modes node. Otherwise put an interface between them. Solved devices connect with `cascade` only if they were solved at the same wavelength and the leads that meet are equal. Keep every mode that carries light at the joint with `modes_per_side`.

## Sweeps and gradients

`sweep` and `finite_difference_gradient` take a graph as their `body`. Nodes that do not depend on the varied input run once in a sweep, and once for each varied input in a gradient.

```python
g = Graph({"w": "width"})
g.add("curve", "sweep", "w", body=body, over="gap", values=[0.1, 0.15, 0.2])
g.add("slope", "finite_difference_gradient", "w", "gap", body=body, wrt=["gap"])
```

The remaining inputs are listed in the order of the body's own inputs. `finite_difference_gradient` uses centered differences, so each varied input costs two evaluations. It returns `{"value": ..., "slopes": {"gap": ...}}`.

## Adding a block

```python
from emepy import Operation
from emepy.graph import register

register("decibel", Operation(("power",), "decibel", lambda p: 10 * np.log10(p), "Power in decibels."))
```

The block is then available to every graph by name. To use it in one run only, pass it as `g.run(ops={"decibel": ...}, ...)`. A graph with one output is itself a block through `g.operation()`.

JSON holds only the recipe. It names blocks and never contains code, so a recipe from elsewhere can only call blocks that are registered on your machine. It can still ask for a large calculation.

## Saved recipes

Recipes keep loading when a block or option is renamed, with a `DeprecationWarning` that gives the new name. For your own blocks, call `emepy.graph.rename(old, new, {"old_option": "new_option"})`. A recipe from a newer EMEPy is refused with a clear error.

A recipe stores only the options you set. `graph.pinned()` returns the same recipe with its defaults written out, so a later change of defaults cannot alter it. Options without a set value, such as the built-in materials, stay unset.

## Repeated cells

`fold_periods(graph)` replaces a chain of equal cells with one `repeat` block that works by doubling. 50 cells take 7 joins in place of 49.
