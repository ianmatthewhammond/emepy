# Differentiating an algorithm graph

Pick the smallest live part of the calculation. The base package needs only the usual CPU dependencies. The optional installation paths use JAX 0.4.38, with SAX 0.14.2 when enabled. Use `python -m pip install -e '.[simphony,test]'` for the lab circuit examples or `.[autodiff,test]` for the stand-alone array backend. Set `JAX_ENABLE_X64=1` before importing JAX. The examples were checked on the CPU backend. GPU throughput has not been measured.

| Changing inputs | Callable | What runs at evaluation time |
|---|---|---|
| Lengths on an existing EME stack | `eme.to_sax(backend="jax")` | Array phase factors and star products, binary periodic doubling |
| Same parameters in an explicit SAX circuit | `eme.to_sax(backend="fg")` | One SAX instance per component using FG |
| Lengths inside a custom recipe | `autodiff.lower(g, example=..., dynamic=...)` | Static modal data plus live array operations |
| Fixed loops over arrays | `autodiff.lower_arrays(g, ops)` | User-supplied JAX kernels with each loop mapped to scan |
| Open Vector strip widths or pixel maps | `autodiff.vector_model` | CPU modal solver with a custom complex reverse rule |
| Full section operators, closed Strip widths, taper controls, open Vector maps | `evolution.evolution`, `strip_model`, `taper_model`, `pixel_model` | Interior material projection and field propagation using arrays only |

## A lab circuit with shared lengths

```python
import jax
import jax.numpy as jnp
from emepy import EME, Layer, MSEMpy
from simphony.classical import ClassicalSim

eme = EME([
    Layer(MSEMpy(1.55, w, .22, mesh=48), 1, 1.55, .159)
    for w in (.46, .54)
], num_periods=3)

component = eme.to_sax()
def objective(lengths):
    s = component(lengths=lengths)
    return jnp.abs(s["right0", "left0"])**2

x = jnp.array([.159, .159])
value, gradient = jax.jit(jax.value_and_grad(objective))(x)
sim = ClassicalSim(ckt=component, wl=[1.55], lengths=x)
sim.add_laser("left0", power=1.)
sim.add_detector("right0")
print(value, gradient, sim.run().detectors["right0"].power)
```

The model snapshots transverse modes, interfaces and topology. Change the lengths of every occurrence of each layer in the base period with the same vector. Rebuild after changing the wavelength, widths, materials or topology. Querying a different wavelength or a negative length produces NaN. Use `jax.vmap` for a batch of lengths. Calling the older `to_simphony()` exports a fully solved snapshot. It remains useful for fast simulation.

**KLU warning.** The pinned SAX/KLU path returned a valid forward transmission but incorrect reverse derivatives in a small reciprocal example. Its gradients were +84.89 and +39.53 where fresh differences of that same KLU circuit gave −10.35 and −8.37. The FG and array implementations agreed with differences. The new length API rejects KLU. The old frozen circuit path is still available. Choose FG explicitly when nesting components in a differentiable SAX circuit. Retest after changing any backend or version.

## Differentiate a complete device

```python
import jax
import jax.numpy as jnp
from emepy import Strip, Taper
from emepy.evolution import taper_model
from emepy.autodiff import sax_component

model = Strip((5, 4), box=(2., 1.6))
shape = Taper(.5, .76, 2., 4)
x = jnp.array([.285, .5, .360, 1., .330, 1.5])
matrix = taper_model(model, shape)
device = sax_component(matrix, x, left_ports=model.modes(.5).count, wavelength=1.55)
def objective(design):
    s = device(design=design)
    return jnp.abs(s["right0", "left0"])**2 - .5*jnp.abs(s["left0", "left0"])**2
print(jax.jit(jax.value_and_grad(objective))(x))
```

The small orders used in these examples are for testing. Converge any actual geometry. The port bases are fixed. All entries of the complex scattering matrix are live, so an objective can include coherent paths and phase-sensitive signals, not just one modal power.

For an open vector map use two alternative implementations with the same inputs and output.

```python
from emepy import Vector
from emepy.autodiff import vector_model
from emepy.evolution import pixel_model

m = Vector(order=(4, 3), symmetry=False, box=(1.6, 1.4), padding=.30)
xe, ye = [-.23, 0., .25], [-.12, .11]
epsilon = jnp.array([[[9.], [11.]]])
lengths = jnp.array([.18])
modal = vector_model(m, .46, .54, edges=(xe, ye))
arrays = pixel_model(m, .46, .54, xe, ye)
print(modal(epsilon, lengths), arrays(epsilon, lengths))
```

Both maps take relative permittivity of shape (interior sections, x cells, y cells) and a vector of section lengths. Without `edges`, vector_model accepts a vector of interior full widths. It uses [JAX custom reverse mode](https://docs.jax.dev/en/latest/_autosummary/jax.custom_vjp.html) and a CPU callback, with a second modal solve in the backward pass. For a real objective the incoming complex weight B represents real(sum(B * dS)). Conjugation belongs in the objective's cotangent. Applying it twice changes phase derivatives. Only first-order reverse mode is supported through this callback.

### Why the array path can work without differentiating eigenvectors

For every uniform section, define E′ = iPH and H′ = iQE. In a common reference basis E = f + b and H = y(f − b), with y real and positive. The propagation generator has blocks

```text
U = (yP + Q/y)/2         V = (Q/y − yP)/2
G = i [[U, V], [−V, −U]]
```

1. Integrate only a short piece of length L / 2^levels. A degree-16 Taylor recurrence for its transfer matrix requires the scaled infinity norm to be at most 0.5. Increase levels when necessary. Excessive doubling also accumulates roundoff.
2. Eliminate the unknown backward amplitude at the left edge with a linear solve. Convert to two-sided scattering before doubling. Strongly growing solutions then never have to traverse the entire section in a transfer matrix.
3. Double by the Redheffer product, then join adjacent sections in the same reference basis. Match fixed modal lead matrices only at the exterior. Truncate the returned matrix to open ports at the very end.

This computes the finite model with no interior eigenvector derivatives. It trades dense matrix products and solves for eigendecompositions. All interior arrays have fixed shape. Repeated steps lower to XLA loops. NumPy provides a reference path with `backend="numpy"`. The JAX array path returns NaN for a failed short-step bound. Check for nonfinite answers and verify power and convergence independently. The array path does not invoke Vector's host warnings. It can inherit the same apparent gain from an inaccurate transverse discretization.

### Specializing a graph

After building the example g in [the graph guide](graphs.md), use the following.

```python
from emepy.autodiff import lower
f = lower(g, example=dict(lead=.46, width=.54, gap=.159), dynamic=("gap",))
curve = jax.jit(jax.vmap(lambda length: f(gap=length)["T"]))
print(curve(jnp.linspace(.1, .2, 21)))
```

Explicit array loops use a different entry point. Each kernel must be pure and JAX compatible. A loop preserves the state pytree, shape and dtype. Its other inputs are constant for the duration of the loop. State-dependent training or database writes belong outside compiled functions.

```python
from emepy import Graph, Operation
from emepy.autodiff import lower_arrays

body = Graph(dict(a="field", phi="angle"))
body.output(body.add("out", "advance", "a", "phi"))
g = Graph(dict(initial="field", theta="angle"))
g.output(g.add("end", "loop", "initial", "theta", body=body, count=32))
ops = {"advance": Operation(("field","angle"), "field",
                            lambda a, phi: a*jnp.exp(1j*phi))}
run = lower_arrays(g, ops)
print(jax.jit(run)(initial=1.+0j, theta=.11))
```

See [the bridge](bridge.md) for the TE grating and leapfrog examples. Run the optional JAX checks with `python -m pytest -o addopts= -q tests/test_autodiff.py tests/test_scan.py tests/test_dynamic.py tests/test_live_vector.py`. On a GPU host, record `jax.devices()`, run 64-bit checks first and synchronize every timing with `block_until_ready()`. Separate compilation from warm throughput. A successful CPU compilation is insufficient to claim a GPU speedup.

For a scaling preflight, evaluate `required_levels([p], [q], [largest_length])` from `emepy.evolution` on representative or worst-case operators. This gives the smallest scaling count for those matrices and lengths only. It cannot anticipate future design changes. Check that objective and derivatives are both finite before accepting a step. A failed bound returns NaN on the traced path, while the NumPy path raises. For an unconstrained optimizer, parameterize positive lengths and permittivities explicitly.
