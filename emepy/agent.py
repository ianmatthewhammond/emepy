"""A plain-data interface to EMEPy for agents and other programs.

Requests and answers are JSON objects, so no Python is needed. Every answer to
"run" carries the checks that say how far to trust it.

    python -m emepy '{"op": "blocks", "produces": "result"}'
    python -m emepy < requests.jsonl
    python -m emepy --mcp
"""

import argparse
from contextlib import redirect_stdout
from importlib import import_module
import json
import multiprocessing
import os
import sys
from typing import Any
import warnings

import numpy as np

from . import __version__
from .blocks import Channels, Network, Ports
from .device import Result
from .graph import _KINDS, Graph, Program, catalog, kinds

GAIN_LIMIT = 1.005


def encode(value):
    """Turn any value of a graph into plain data. Complex numbers become [real, imaginary]."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (complex, np.complexfloating)):
        return [float(value.real), float(value.imag)]
    if isinstance(value, np.ndarray):
        return encode(np.stack([value.real, value.imag], -1).tolist() if np.iscomplexobj(value) else value.tolist())
    if isinstance(value, dict):
        return {str(k): encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(v) for v in value]
    if hasattr(value, "data") and callable(value.data):
        return encode(value.data())
    if isinstance(value, Ports):
        return dict(s=encode(np.asarray(value.s)), ports=list(value.names))
    if isinstance(value, Network):
        sides = [v if isinstance(v, int) else v.count if isinstance(v, Channels) else len(v.beta)
                 for v in (value.left, value.right)]
        return dict(s=encode(np.asarray(value.s)), left=sides[0], right=sides[1])
    if hasattr(value, "beta"):
        return dict(beta=encode(np.asarray(value.beta)[: value.count]), modes=int(value.count))
    return repr(value)


def _recipe(data):
    return Graph.from_json(data) if isinstance(data, str) else Graph._load(data)


def _problem(error):
    return dict(type=type(error).__name__, message=str(error), notes=list(getattr(error, "__notes__", [])))


def check(recipe):
    """Check every connection and option of a recipe without running it."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        program = Program(_recipe(recipe))
    return dict(
        inputs=program.inputs,
        outputs={name: program.kinds[name] for name in program.outputs},
        nodes=[dict(name=node.name, block=node.op, gives=program.kinds[node.name]) for node, _, _ in program.plan],
        warnings=sorted({str(w.message) for w in caught}),
    )


def pin(recipe):
    """The same recipe with current block names and every default written out, to save with a design."""
    return json.loads(_recipe(recipe).pinned().to_json())


def _audit(name, value):
    """The evidence for one node, or None when it carries no solution."""
    if isinstance(value, Result):
        ok = True if value.converged else None if value.within_tolerance else False
        found = dict(node=name, ok=ok, uncertainty=value.uncertainty, tolerance=value.tolerance)
        if ok is None:
            found["advice"] = "This method cannot confirm its own answer. Compare with method vector"
        elif not ok:
            found["advice"] = "Raise tolerance, simplify the device, or read the history of the result"
        return found
    if isinstance(value, Ports):
        gain = float(np.linalg.norm(value.s, 2) ** 2)
        found = dict(node=name, ok=None if gain <= GAIN_LIMIT else False, max_gain=gain)
        found["advice"] = (
            "Convergence was not checked. Repeat with a higher order, a larger box and, for tapers, more slices"
            if gain <= GAIN_LIMIT else "Power is created. The basis is too coarse for this device"
        )
        return found
    return None


# Values that no solve has confirmed. A whole-device solve starts a new chain of
# evidence, and everything assembled from modes or networks has none.
_UNCONFIRMED = {"modes", "guided", "network", "ports", "derivatives"}
_PLAIN = {"width", "length", "wavelength", "index", "section", "device", "layout"}


def _confirmed(program, checks, path=""):
    """Which values of a program rest only on solves that confirmed themselves, by name."""
    found = {}
    for name, kind in program.inputs.items():
        found[name] = "plain" if kind in _PLAIN else "no"
    for node, _, _ in program.plan:
        kind = program.kinds[node.name]
        given = {found[k] for k in node.needs}
        here = f"{path}{node.name}"
        body = node.attrs.get("body")
        if kind in _UNCONFIRMED or "no" in given:
            state = "no"
        elif kind == "result":
            state = "yes" if checks.get(here, {}).get("ok") is True else "no"
        elif isinstance(body, Graph):
            inner = Program(body)
            states = _confirmed(inner, checks, here + "/")
            worst = {states[k] for k in inner.outputs}
            state = "no" if "no" in worst else "yes" if "yes" in worst | given else "plain"
        elif "yes" in given:
            state = "yes"
        else:
            # Geometry needs no evidence. Any other value came from somewhere unknown.
            state = "plain" if kind in _PLAIN else "no"
        found[node.name] = state
    return found


def run(recipe, inputs=None):
    """Run a recipe.

    verified is true only if every solve confirmed its own convergence and
    every output rests on such a solve. unconfirmed lists the outputs that do
    not.
    """
    checks = {}

    def observe(name, value):
        found = _audit(name, value)
        if found is not None:
            found["solves"] = checks.get(name, {}).get("solves", 0) + 1
            # Keep the least convincing solve of each node in a sweep.
            checks[name] = max(checks.get(name, found), found, key=_doubt) | dict(solves=found["solves"])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        program = Program(_recipe(recipe))
        outputs = program.run(dict(inputs or {}), observe)
    states = _confirmed(program, checks)
    unconfirmed = [name for name in outputs if states[name] == "no"]
    return dict(
        outputs=encode(outputs),
        verified=bool(checks) and not unconfirmed and all(c["ok"] is True for c in checks.values()),
        unconfirmed=unconfirmed,
        checks=encode(list(checks.values())),
        warnings=sorted({str(w.message) for w in caught}),
    )


def _doubt(found):
    return ({True: 0, None: 1, False: 2}[found["ok"]], found.get("uncertainty", found.get("max_gain", 0)))


def solve(device, **options):
    """Solve plain device data, as from Device.data()."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = _KINDS["device"]["coerce"](device).solve(**options)
    return dict(result=encode(result), verified=result.converged)


EXAMPLES = {
    "taper": dict(
        about="A strip taper with material dispersion, solved to a tolerance.",
        inputs=dict(wl=1.55, narrow=0.5, wide=0.8, length=4.0),
        recipe=dict(
            schema=1,
            inputs=[["wl", "wavelength"], ["narrow", "width"], ["wide", "width"], ["length", "length"]],
            nodes=[
                dict(name="si", op="material", refs=["wl"], attrs=dict(name="si")),
                dict(name="oxide", op="material", refs=["wl"], attrs=dict(name="sio2")),
                dict(name="shape", op="linear_strip_taper", refs=["narrow", "wide", "length"],
                     attrs=dict(slices=8, core={"$ref": "si"}, clad={"$ref": "oxide"}, wavelength={"$ref": "wl"})),
                dict(name="solved", op="solve", refs=["shape"], attrs=dict(excitation="te0", tolerance=0.01)),
                dict(name="T", op="power", refs=["solved"], attrs={}),
            ],
            outputs=["T"],
        ),
    ),
    "custom_solver": dict(
        about="A solver assembled from modes, interfaces and propagation. Convergence is up to you.",
        inputs=dict(outer=0.46, inner=0.54, gap=0.159),
        recipe=dict(
            schema=1,
            inputs=[["outer", "width"], ["inner", "width"], ["gap", "length"]],
            nodes=[
                dict(name="a", op="strip_modes", refs=["outer"], attrs=dict(order=[8, 7])),
                dict(name="b", op="strip_modes", refs=["inner"], attrs=dict(order=[8, 7])),
                dict(name="enter", op="interface", refs=["a", "b"], attrs={}),
                dict(name="middle", op="propagate", refs=["b", "gap"], attrs={}),
                dict(name="leave", op="interface", refs=["b", "a"], attrs={}),
                dict(name="half", op="cascade", refs=["enter", "middle"], attrs={}),
                dict(name="whole", op="cascade", refs=["half", "leave"], attrs={}),
                dict(name="open", op="ports", refs=["whole"], attrs={}),
                dict(name="T", op="power", refs=["open"], attrs={}),
            ],
            outputs=["T"],
        ),
    ),
    "sweep": dict(
        about="Another recipe run at several values of one input. The other inputs follow in the order of the body.",
        inputs=dict(wl=1.55, narrow=0.5, wide=0.6),
        recipe=dict(
            schema=1,
            inputs=[["wl", "wavelength"], ["narrow", "width"], ["wide", "width"]],
            nodes=[dict(name="curve", op="sweep", refs=["wl", "narrow", "wide"], attrs=dict(
                over="length", values=[0.5, 1.0],
                body={"$graph": dict(
                    schema=1,
                    inputs=[["wl", "wavelength"], ["narrow", "width"], ["wide", "width"], ["length", "length"]],
                    nodes=[
                        dict(name="shape", op="linear_strip_taper", refs=["narrow", "wide", "length"],
                             attrs=dict(slices=2, core=3.48, clad=1.44, wavelength={"$ref": "wl"})),
                        dict(name="solved", op="solve", refs=["shape"], attrs=dict(excitation="te0", tolerance=0.02)),
                        dict(name="T", op="power", refs=["solved"], attrs={}),
                    ],
                    outputs=["T"],
                )},
            ))],
            outputs=["curve"],
        ),
    ),
    "gdsfactory_component": dict(
        about="A component of the active PDK by name. Needs the layout extra and an activated PDK.",
        inputs=dict(wl=1.55),
        recipe=dict(
            schema=1,
            inputs=[["wl", "wavelength"]],
            nodes=[
                dict(name="drawn", op="component", refs=["wl"],
                     attrs=dict(component="taper", settings=dict(length=2, width1=0.5, width2=0.8),
                                indices=dict(si=3.476, sio2=1.444))),
                dict(name="solved", op="solve_layout", refs=["drawn"], attrs=dict(tolerance=0.02)),
            ],
            outputs=["solved"],
        ),
    ),
}


def _operations():
    return {
        "help": (lambda: dict(version=__version__, operations=sorted(_operations()), start=(
            "Read examples, then blocks and kinds. Use check before run. Trust a number only if verified is true."
        )), "What this interface offers"),
        "blocks": (lambda accepts=None, produces=None: catalog(accepts=accepts, produces=produces),
                   "Available blocks, optionally by the kind they accept or produce"),
        "kinds": (kinds, "Kinds of value that connect blocks"),
        "examples": (lambda: EXAMPLES, "Working recipes with inputs"),
        "check": (check, "Check a recipe without running it"),
        "pin": (pin, "Write every default into a recipe, to save with a design"),
        "run": (run, "Run a recipe with inputs"),
        "solve": (solve, "Solve plain device data directly"),
    }


def handle(request):
    """Answer one request. Never raises, so a bad request cannot stop a session."""
    try:
        if not isinstance(request, dict) or not isinstance(request.get("op"), str):
            raise ValueError('A request is an object with an "op", such as {"op": "help"}')
        arguments = {k: v for k, v in request.items() if k != "op"}
        operations = _operations()
        if request["op"] not in operations:
            raise ValueError(f"Unknown op {request['op']!r}. Choose from {sorted(operations)}")
        return dict(ok=True, answer=operations[request["op"]][0](**arguments))
    except Exception as error:  # reported to the caller
        return dict(ok=False, error=_problem(error))


def _load(modules):
    # Answers go to standard output, so anything a module prints must not.
    with redirect_stdout(sys.stderr):
        for name in modules:
            module = import_module(name)
            if hasattr(module, "setup"):
                module.setup()


def _child(connection, request, modules):
    # Printed output must not mix with the JSON answers of the parent.
    os.dup2(2, 1)
    _load(modules)
    connection.send(handle(request))


def handle_within(request, seconds=None, modules=()):
    """Answer in a separate process, and stop it when the time is up."""
    if seconds is None:
        return handle(request)
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_child, args=(sender, request, tuple(modules)), daemon=True)
    process.start()
    sender.close()
    try:
        if receiver.poll(seconds):
            return receiver.recv()
        message = f"Stopped after {seconds:g} s. Use a looser tolerance, fewer slices or a smaller device"
        return dict(ok=False, error=dict(type="TimeoutError", message=message, notes=[]))
    except EOFError:
        return dict(ok=False, error=dict(type="ProcessError", message="The solver process ended early", notes=[]))
    finally:
        process.kill()
        process.join()


def mcp_server(seconds=600, modules=()):
    """Offer the same operations as tools over the Model Context Protocol."""
    from mcp.server.mcpserver import MCPServer

    server = MCPServer("emepy", instructions=(
        "Simulate photonic devices with eigenmode expansion. Dimensions are in micrometers. Start with examples "
        "and list_blocks, then check_recipe, then run_recipe. Report a number as reliable only if verified is true."
    ))

    def answer(op, **arguments):
        return handle_within(dict(op=op, **arguments), seconds if op in ("run", "solve") else None, modules)

    @server.tool()
    def examples() -> dict[str, Any]:
        """Working recipes with inputs. Read this first."""
        return answer("examples")

    @server.tool()
    def list_blocks(accepts: str | None = None, produces: str | None = None) -> dict[str, Any]:
        """Solver blocks with their inputs, options and defaults, optionally by the kind of value."""
        return answer("blocks", accepts=accepts, produces=produces)

    @server.tool()
    def list_kinds() -> dict[str, Any]:
        """Kinds of value that connect blocks, with units."""
        return answer("kinds")

    @server.tool()
    def check_recipe(recipe: dict[str, Any]) -> dict[str, Any]:
        """Check every connection and option of a recipe without running it."""
        return answer("check", recipe=recipe)

    @server.tool()
    def run_recipe(recipe: dict[str, Any], inputs: dict[str, Any]) -> dict[str, Any]:
        """Run a recipe. verified says whether every solve confirmed its own convergence."""
        return answer("run", recipe=recipe, inputs=inputs)

    return server


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m emepy", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("request", nargs="?", help="One JSON request. Without it, read one per line from stdin")
    parser.add_argument("--time-limit", type=float, metavar="SECONDS", help="Stop any request that takes longer")
    parser.add_argument("--load", action="append", default=[], metavar="MODULE",
                        help="Import a module that registers blocks or activates a PDK. Its setup() is called if present")
    parser.add_argument("--mcp", action="store_true", help="Serve tools over MCP on stdin and stdout")
    options = parser.parse_args(argv)
    _load(options.load)
    if options.mcp:
        mcp_server(options.time_limit or 600, options.load).run()
        return 0
    failed = False
    for line in [options.request] if options.request else sys.stdin:
        if not line.strip():
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError as error:
            reply = dict(ok=False, error=_problem(error))
        else:
            reply = handle_within(request, options.time_limit, options.load)
        failed |= not reply["ok"]
        print(json.dumps(reply, allow_nan=False), flush=True)
    return int(failed)
