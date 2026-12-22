# Running EMEPy from an agent

Every operation takes and returns JSON, so an agent or another program needs no Python. It can discover the solver blocks, assemble a recipe, check it, run it and see how far to trust the answer.

## Command line

```bash
python -m emepy '{"op": "help"}'
python -m emepy '{"op": "examples"}'
python -m emepy '{"op": "blocks", "accepts": "section"}'
python -m emepy --time-limit 300 < requests.jsonl
```

Without an argument it reads one request per line and answers each on one line. A failed request returns `"ok": false` with the type, the message and the graph node that failed, and the session continues.

| Operation | Arguments | Answer |
|---|---|---|
| `help`, `examples`, `kinds` | | What exists, and working recipes |
| `blocks` | `accepts`, `produces` | Blocks with inputs, output, options and defaults |
| `check` | `recipe` | The kind of every value and any renamed blocks, or the first problem. Runs no solver |
| `pin` | `recipe` | The same recipe with its defaults written out, so it keeps its meaning when defaults change |
| `run` | `recipe`, `inputs` | Outputs, `verified`, `unconfirmed`, `checks` and `warnings` |
| `solve` | `device` and options of `Device.solve` | One result and `verified` |

## Trusting an answer

`verified` is true only if every solve in the recipe confirmed its own convergence, including solves inside sweeps, and every output rests on such a solve. `unconfirmed` lists the outputs that do not.

- `solve` and `solve_layout` check themselves. If they miss their tolerance, `verified` is false and `checks` names the node.
- `solve` and `solve_layout` with `method="fd_modes"` estimate the light their few modes miss, but cannot confirm it. `verified` stays false and `ok` is at best null.
- A solver assembled from modes and interfaces has no built-in convergence test, so its `ok` is null and `verified` is false. Repeat it with a finer basis or compare it with `solve`.
- Networks, circuits and slopes are never confirmed, even when they start from solved devices. Joining devices drops the light between them that no kept mode carries, and slopes depend on a fixed resolution or a step size.
- `ok` is false when a network creates power, which means the basis is too coarse.

Convergence is not the same as being right about the device. Materials and layer thickness still come from the recipe. So does the number of slices of a `linear_strip_taper`, so raise it until powers settle. `solve_layout` refines its own slices.

## Model Context Protocol

```bash
pip install 'emepy[mcp]'
python -m emepy --mcp --time-limit 600
```

This serves the tools `examples`, `list_blocks`, `list_kinds`, `check_recipe` and `run_recipe` on standard input and output. Each run has its own process, which is stopped at the time limit.

## Your own blocks and PDK

Pass `--load my_module` to import a module first. It can call `emepy.graph.register`. If it has a `setup` function, that is called too, for example to activate a gdsfactory PDK:

```python
def setup():
    import gdsfactory as gf

    gf.gpdk.get_generic_pdk().activate()
```

Recipes contain no code and can only name registered blocks. They can still ask for large calculations, so set a time limit when recipes come from elsewhere.
