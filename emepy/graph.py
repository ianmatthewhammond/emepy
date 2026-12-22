"""Solver recipes built from named, typed blocks.

A graph describes a calculation as data. Each node names a block, the values
it reads and its options. The blocks live in a registry, so a recipe can be
written, stored and checked before anything runs. See emepy.blocks for the
blocks that ship with EMEPy, and catalog() for their descriptions.
"""

from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
from inspect import Parameter, signature
import json
import warnings
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Operation:
    """One block. fn takes the inputs in order and its options as keywords.

    An input of "modes|guided" accepts either kind. help maps an option to one
    line about its meaning, option_kinds to the kind of value it holds, and
    choices to its allowed values. Defaults and input names are read from fn.
    """

    inputs: tuple[str, ...]
    output: str
    fn: Callable
    summary: str = ""
    help: dict = field(default_factory=dict)
    option_kinds: dict = field(default_factory=dict)
    choices: dict = field(default_factory=dict)

    def describe(self):
        options = {}
        parameters = list(signature(self.fn).parameters.items())
        for name, p in parameters[len(self.inputs):]:
            if p.kind in (Parameter.VAR_KEYWORD, Parameter.VAR_POSITIONAL):
                continue
            entry = {"help": self.help.get(name, "")}
            if p.default is Parameter.empty:
                entry["required"] = True
            else:
                entry["default"] = list(p.default) if isinstance(p.default, tuple) else p.default
            if name in self.option_kinds:
                entry["kind"] = self.option_kinds[name]
            if name in self.choices:
                entry["choices"] = list(self.choices[name])
            options[name] = entry
        named = [name for name, p in parameters[:len(self.inputs)] if p.kind is not Parameter.VAR_POSITIONAL]
        names = named if len(named) == len(self.inputs) else list(self.inputs)
        return dict(inputs=list(self.inputs), input_names=names, output=self.output, summary=self.summary,
                    options=options)


@dataclass(frozen=True)
class Ref:
    """Read an option from another value in the graph, such as a wavelength input."""

    name: str


@dataclass(frozen=True)
class Node:
    name: str
    op: str
    refs: tuple[str, ...]
    attrs: dict

    @property
    def needs(self):
        """Every value this node reads, through inputs or options."""
        return self.refs + tuple(v.name for v in self.attrs.values() if isinstance(v, Ref))


_OBSERVER = ContextVar("observer", default=None)
_PATH = ContextVar("path", default=())
_REGISTRY = {}
_KINDS = {}
_RENAMED = {}
SCHEMA = 1
# Version n maps to a function that turns a version n recipe into version n + 1.
_MIGRATIONS = {}

# These take a whole graph as an option, so the graph itself evaluates them.
# "..." stands for the inputs of that graph, and "state" for any one kind.
_NESTED = {
    "loop": dict(
        inputs=["state", "..."], input_names=["state", "..."], output="state",
        summary="Apply a graph repeatedly. Its first input is the state, and its output replaces it.",
        options=dict(body={"help": "Graph for one step. In JSON {\"$graph\": recipe}", "required": True},
                     count={"help": "Number of steps, 0 or more", "required": True}),
    ),
    "sweep": dict(
        inputs=["..."], input_names=["..."], output="series",
        summary=("Evaluate a graph at several values of one of its inputs. The other inputs come from "
                 "this node, in order. Parts that do not depend on the swept input run once."),
        options=dict(body={"help": "Graph to evaluate. In JSON {\"$graph\": recipe}", "required": True},
                     over={"help": "Name of the swept input", "required": True},
                     values={"help": "List of values", "required": True}),
    ),
    "finite_difference_gradient": dict(
        inputs=["..."], input_names=["..."], output="derivatives",
        summary=("Centered differences of a graph's scalar output. The inputs are the graph's inputs, in order. A "
                 "solve block in it can refine differently on each side, so use steps that change the output by "
                 "more than its tolerance."),
        options=dict(body={"help": "Graph with one scalar output. In JSON {\"$graph\": recipe}", "required": True},
                     wrt={"help": "Names of the inputs to vary", "required": True},
                     step={"help": "Change in each input, in its own unit", "default": 1e-4}),
    ),
    "power_gradient": dict(
        inputs=["..."], input_names=["..."], output="derivatives",
        summary=("Power through a device and its exact gradient, from one full-vector solve. The body returns a "
                 "device. The varied inputs must not change its leads."),
        options=dict(body={"help": "Graph with one device output", "required": True},
                     wrt={"help": "Names of the scalar inputs to vary", "required": True},
                     source={"help": "Incident port", "default": "left@0"},
                     out={"help": "Outgoing port", "default": "right@0"},
                     density={"help": "Harmonics per µm. Fixed, so check it with solve first", "default": 6.5}),
    ),
}


def register(name, operation, *, replace=False):
    """Make a block available to every graph by name."""
    name = _name(name)
    if name in _NESTED or (name in _REGISTRY and not replace):
        raise ValueError(f"A block named {name} already exists")
    if _RENAMED.get(name, (name,))[0] != name:
        raise ValueError(f"{name} is the old name of {_RENAMED[name][0]}. Saved recipes still use it, so pick another")
    _REGISTRY[name] = operation


def rename(old, new, options=None):
    """Keep saved recipes working after a block or its options change names.

    options maps old option names to new ones. Use old == new to rename options
    only. A recipe that uses the old names still loads, with a warning.
    """
    if old != new and old in _REGISTRY:
        raise ValueError(f"{old} is still a block")
    _RENAMED[_name(old)] = (_name(new), dict(options or {}))


def _current(op, attrs):
    seen = set()
    while op in _RENAMED and op not in seen:
        seen.add(op)
        new, options = _RENAMED[op]
        moved = {options.get(k, k): v for k, v in attrs.items()}
        if new != op or moved.keys() != attrs.keys():
            changes = [f"{op} is now {new}"] if new != op else []
            changes += [f"option {k} of {new} is now {v}" for k, v in options.items() if k in attrs]
            warnings.warn(f"This recipe uses old names: {', '.join(changes)}", DeprecationWarning, stacklevel=4)
        op, attrs = new, moved
    return op, attrs


def register_kind(name, summary, check=None, coerce=None, scalar=False):
    """Describe a type of value. check raises on bad values, coerce accepts plain JSON data."""
    _KINDS[_name(name)] = dict(summary=summary, check=check, coerce=coerce, scalar=scalar)


def _registry(ops=None):
    from . import blocks  # noqa: F401  registers the standard blocks

    return {**_REGISTRY, **(ops or {})}


def catalog(*, accepts=None, produces=None, ops=None):
    """Describe the available blocks as plain data, optionally by input or output kind.

    accepts also finds blocks that take the kind as an option, through Ref.
    """
    entries = {name: op.describe() for name, op in _registry(ops).items()}
    entries.update(deepcopy(_NESTED))
    return {
        name: entry
        for name, entry in sorted(entries.items())
        if (accepts is None or any(_accepts(k, accepts) for k in entry["inputs"])
            or any(o.get("kind") == accepts for o in entry["options"].values()))
        and (produces is None or entry["output"] == produces)
    }


def kinds():
    """Describe the types of value that connect blocks."""
    _registry()
    return {name: k["summary"] for name, k in sorted(_KINDS.items())}


def _accepts(expected, actual):
    return actual in expected.split("|")


def _check(kind, value):
    check = _KINDS.get(kind, {}).get("check")
    if check is not None:
        check(value)


def _name(name):
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError(f"Invalid graph name {name!r}")
    return name


def _encode(obj):
    return json.dumps(obj, allow_nan=False, separators=(",", ":"))


def _pack(value):
    if isinstance(value, Graph):
        return {"$graph": value._data()}
    if isinstance(value, Ref):
        return {"$ref": value.name}
    return value


def _holds_reference(value):
    if isinstance(value, dict):
        return bool({"$ref", "$graph"} & set(value)) or any(map(_holds_reference, value.values()))
    return isinstance(value, list) and any(map(_holds_reference, value))


def _unpack(value):
    if isinstance(value, dict) and set(value) == {"$graph"}:
        return Graph._load(value["$graph"])
    if isinstance(value, dict) and set(value) == {"$ref"}:
        return Ref(value["$ref"])
    return value


class Graph:
    """Builder for a graph of named values. Nodes can only read earlier values."""

    def __init__(self, inputs):
        self.inputs = {_name(k): _name(v) for k, v in inputs.items()}
        self.nodes = ()
        self.outputs = ()

    def _names(self):
        return set(self.inputs) | {n.name for n in self.nodes}

    def add(self, name, op, /, *refs, **attrs):
        """Add one block and return its name. Wrap an option in Ref to read it from the graph."""
        names = self._names()
        if _name(name) in names:
            raise ValueError(f"Duplicate graph name {name}")
        clean = {}
        for key, value in attrs.items():
            if isinstance(value, Graph):
                value = deepcopy(value)
            elif isinstance(value, Ref):
                value = Ref(_name(value.name))
            else:
                value = json.loads(_encode(value))
                if _holds_reference(value):
                    raise ValueError(f"{name}: $ref and $graph can only be the whole value of {key}, not a part of it")
            clean[key] = value
        node = Node(name, _name(op), tuple(refs), clean)
        missing = [r for r in node.needs if _name(r) not in names]
        if missing:
            raise ValueError(f"Unknown or forward edge {missing[0]} in {name}")
        _static(node)
        self.nodes += (node,)
        return name

    def output(self, *refs):
        names = self._names()
        if not refs or len(set(refs)) != len(refs) or any(_name(k) not in names for k in refs):
            raise ValueError("Expected distinct output names present in graph")
        self.outputs = tuple(refs)
        return self

    def _plan(self, ops=None):
        """Resolve blocks and check every connection. Runs no solver."""
        if not self.outputs:
            raise ValueError("Declare graph outputs first")
        registry = _registry(ops)
        kinds = dict(self.inputs)
        plan = []
        for node in self.nodes:
            given = tuple(kinds[x] for x in node.refs)
            _static(node)
            if node.op in _NESTED:
                op = _nested(node, given, ops)
                attrs = {}
            else:
                if node.op not in registry:
                    raise ValueError(f"Unregistered operation {node.op} in {node.name}. See catalog()")
                op, attrs = registry[node.op], deepcopy(node.attrs)
                if len(given) != len(op.inputs) or not all(map(_accepts, op.inputs, given)):
                    raise TypeError(f"{node.name} expected {op.inputs}, got {given}")
                for key, value in attrs.items():
                    if isinstance(value, Graph):
                        raise TypeError(f"{node.name} does not take a graph as {key}")
                self._check_options(node, op, attrs, kinds)
                try:
                    signature(op.fn).bind(*node.refs, **attrs)
                except TypeError as error:
                    known = sorted(op.describe()["options"])
                    raise TypeError(f"{node.name}: {error}. Options of {node.op} are {known}") from None
            kinds[node.name] = _name(op.output)
            plan.append((node, op, attrs))
        return plan, kinds

    @staticmethod
    def _check_options(node, op, attrs, kinds):
        if "wavelength" in kinds.values() and "wavelength" in op.option_kinds and "wavelength" not in attrs:
            raise TypeError(f'{node.name} ignores the wavelength of this graph. Set its wavelength option, for '
                            f'example to {{"$ref": "{next(k for k, v in kinds.items() if v == "wavelength")}"}}')
        for key, value in attrs.items():
            kind, allowed = op.option_kinds.get(key), op.choices.get(key)
            if isinstance(value, Ref):
                if kind is not None and kinds[value.name] != kind:
                    raise TypeError(f"{node.name} needs a value of kind {kind} for {key}, got {kinds[value.name]}")
            elif allowed is not None and value not in allowed:
                raise ValueError(f"{node.name}: {key} is one of {list(allowed)}, got {value!r}")
            elif kind is not None and isinstance(value, str):
                raise TypeError(f'{node.name}: {key} is text. To read it from the graph use {{"$ref": "{value}"}}')

    def pinned(self, ops=None):
        """The same recipe with its defaults written out, so later changes to defaults cannot alter it.

        Options that are None by default, such as the built-in materials, stay unset.
        """
        registry, result = _registry(ops), Graph(self.inputs)
        for node in self.nodes:
            attrs = {k: v.pinned(ops) if isinstance(v, Graph) else v for k, v in node.attrs.items()}
            described = _NESTED.get(node.op) or registry[node.op].describe()
            defaults = {k: o["default"] for k, o in described["options"].items() if o.get("default") is not None}
            result.add(node.name, node.op, *node.refs, **{**defaults, **attrs})
        return result.output(*self.outputs)

    def compile(self, ops=None):
        """Bind blocks and check all connections, then return a function of the inputs."""
        program = Program(self, ops)
        return lambda **values: program.run(values)

    def run(self, ops=None, **values):
        return self.compile(ops)(**values)

    def operation(self, ops=None, summary=""):
        """Turn this graph into a block with one output, for use in another graph."""
        if len(self.outputs) != 1:
            raise ValueError("Graph operation needs exactly one output")
        program = Program(self, ops)
        names, (key,) = tuple(self.inputs), self.outputs

        def call(*args):
            return program.run(dict(zip(names, args, strict=True)))[key]

        return Operation(tuple(self.inputs.values()), program.kinds[key], call, summary)

    def _data(self):
        nodes = [
            dict(name=n.name, op=n.op, refs=list(n.refs), attrs={k: _pack(v) for k, v in n.attrs.items()})
            for n in self.nodes
        ]
        return dict(schema=SCHEMA, inputs=list(self.inputs.items()), nodes=nodes, outputs=list(self.outputs))

    def to_json(self):
        """The recipe only. Block code and input values are not included."""
        return _encode(self._data())

    @classmethod
    def _load(cls, d):
        version = d.get("schema") if isinstance(d, dict) else None
        if type(version) is int and version > SCHEMA:
            raise ValueError(f"Recipe schema {version} needs a newer EMEPy. This one reads up to {SCHEMA}")
        while version in _MIGRATIONS and version < SCHEMA:
            d = _MIGRATIONS[version](d)
            version = d["schema"]
        if version != SCHEMA or set(d) != {"schema", "inputs", "nodes", "outputs"}:
            raise ValueError("Unknown graph schema")
        if (
            any(not isinstance(d[k], list) for k in ("inputs", "nodes", "outputs"))
            or any(not isinstance(x, (list, tuple)) or len(x) != 2 for x in d["inputs"])
        ):
            raise ValueError("Expected input pairs, a node list and an output list")
        inputs = dict(d["inputs"])
        if len(inputs) != len(d["inputs"]):
            raise ValueError("Repeated input")
        graph = cls(inputs)
        for row in d["nodes"]:
            if not isinstance(row, dict) or set(row) != {"name", "op", "refs", "attrs"}:
                raise ValueError("Invalid node record")
            if not isinstance(row["refs"], list) or not isinstance(row["attrs"], dict):
                raise ValueError("Expected a list of incoming edges and named attributes")
            op, attrs = _current(row["op"], row["attrs"])
            graph.add(row["name"], op, *row["refs"], **{k: _unpack(v) for k, v in attrs.items()})
        return graph.output(*d["outputs"])

    @classmethod
    def from_json(cls, text):
        return cls._load(json.loads(text))


class Program:
    """A checked graph bound to its blocks."""

    def __init__(self, graph, ops=None):
        self.plan, self.kinds = graph._plan(ops)
        self.inputs, self.outputs = dict(graph.inputs), graph.outputs

    def _inputs(self, values):
        if values.keys() != self.inputs.keys():
            raise ValueError(f"Expected inputs {tuple(self.inputs)}")
        ready = {}
        for name, kind in self.inputs.items():
            coerce = _KINDS.get(kind, {}).get("coerce")
            value = values[name]
            ready[name] = coerce(value) if coerce is not None else value
            _check(kind, ready[name])
        return ready

    def _evaluate(self, values, nodes):
        for node, op, attrs in nodes:
            options = {k: values[v.name] if isinstance(v, Ref) else v for k, v in attrs.items()}
            try:
                path = _PATH.get() + (node.name,)
                token = _PATH.set(path)
                try:
                    value = op.fn(*(values[k] for k in node.refs), **options)
                finally:
                    _PATH.reset(token)
                _check(self.kinds[node.name], value)
            except (ValueError, TypeError, ArithmeticError, np.linalg.LinAlgError) as error:
                error.add_note(f"in graph node {node.name} ({node.op})")
                raise
            values[node.name] = value
            if _OBSERVER.get() is not None:
                _OBSERVER.get()("/".join(path), value)
        return values

    def run(self, values, observe=None):
        """Evaluate the outputs.

        observe(path, value) sees every node as it finishes, including those
        inside sweeps and loops, whose path starts with the outer node.
        """
        token = None if observe is None else _OBSERVER.set(observe)
        try:
            done = self._evaluate(self._inputs(values), self.plan)
        finally:
            if token is not None:
                _OBSERVER.reset(token)
        return {name: done[name] for name in self.outputs}

    def run_many(self, base, name, points):
        """Vary one input. Nodes that do not depend on it are evaluated once."""
        moving, fixed, live = [], [], {name}
        for step in self.plan:
            if live.intersection(step[0].needs):
                live.add(step[0].name)
                moving.append(step)
            else:
                fixed.append(step)
        shared = self._evaluate(self._inputs({**base, name: points[0]}), fixed)
        results = []
        for point in points:
            values = {**shared, **{name: self._inputs({**base, name: point})[name]}}
            values = self._evaluate(values, moving)
            results.append({k: values[k] for k in self.outputs})
        return results


def _static(node):
    """Checks on options that decide the shape of the calculation."""
    if node.op in _NESTED:
        expected = _NESTED[node.op]["options"]
        required = {k for k, v in expected.items() if v.get("required")}
        if not required <= set(node.attrs) <= set(expected) or not isinstance(node.attrs.get("body"), Graph):
            raise ValueError(f"{node.op} takes the options {sorted(expected)}, with body a graph")
    if node.op in ("repeat", "loop"):
        count = node.attrs.get("count")
        if type(count) is not int or count < int(node.op == "repeat"):
            raise ValueError(f"Invalid {node.op} count")


def _nested(node, given, ops):
    program = Program(node.attrs["body"], ops)
    names = list(program.inputs)
    if node.op == "loop":
        if len(program.outputs) != 1 or not names:
            raise ValueError("Loop body needs a state input and one state output")
        (key,) = program.outputs
        if program.kinds[key] != program.inputs[names[0]]:
            raise TypeError("Loop must preserve the state type")
        _match_inputs(node, given, program.inputs, names)
        count = node.attrs["count"]

        def loop(state, *fixed):
            for _ in range(count):
                state = program.run(dict(zip(names, (state, *fixed))))[key]
            return state

        return Operation(given, program.kinds[key], loop)

    if node.op == "sweep":
        over, points = node.attrs["over"], node.attrs["values"]
        if over not in names or not isinstance(points, list) or not points:
            raise ValueError("Sweep needs the name of a body input and a list of values")
        names.remove(over)
        _match_inputs(node, given, program.inputs, names)

        def sweep(*fixed):
            rows = program.run_many(dict(zip(names, fixed)), over, points)
            return {over: points, **{k: [row[k] for row in rows] for k in program.outputs}}

        return Operation(given, "series", sweep)

    if node.op == "power_gradient":
        return _power_gradient(node, given, program, names)

    wrt, step = node.attrs["wrt"], node.attrs.get("step", 1e-4)
    scalar = len(program.outputs) == 1 and _KINDS.get(program.kinds[program.outputs[0]], {}).get("scalar")
    if not scalar or not isinstance(wrt, list) or not wrt or not set(wrt) <= set(names) or not step > 0:
        raise ValueError("Gradient needs a body with one scalar output, input names in wrt and a positive step")
    _match_inputs(node, given, program.inputs, names)
    (key,) = program.outputs

    def gradient(*args):
        center = dict(zip(names, args))
        slopes = {}
        for name in wrt:
            x = center[name]
            low, high = program.run_many({k: v for k, v in center.items() if k != name}, name, [x - step, x + step])
            slopes[name] = float((high[key] - low[key]) / (2 * step))
        return dict(value=program.run(center)[key], slopes=slopes)

    return Operation(given, "derivatives", gradient)


def _power_gradient(node, given, program, names):
    wrt, settings = node.attrs["wrt"], dict(node.attrs)
    if len(program.outputs) != 1 or program.kinds[program.outputs[0]] != "device":
        raise TypeError("power_gradient needs a body with one device output")
    if not isinstance(wrt, list) or not wrt or any(
        not _KINDS.get(program.inputs.get(k), {}).get("scalar") for k in wrt
    ):
        raise ValueError("wrt lists scalar inputs of the body")
    _match_inputs(node, given, program.inputs, names)
    (key,) = program.outputs
    ports = {k: settings[k] for k in ("source", "out") if k in settings}

    def evaluate(*args):
        from .gradient import power_gradient

        center = dict(zip(names, args))

        def build(x):
            return program.run({**center, **dict(zip(wrt, map(float, x)))})[key]

        found = power_gradient(build, [center[k] for k in wrt], density=settings.get("density", 6.5), **ports)
        return dict(value=found.power, slopes=dict(zip(wrt, found.slopes.tolist())))

    return Operation(given, "derivatives", evaluate)


def _match_inputs(node, given, inputs, names):
    expected = tuple(inputs[k] for k in names)
    if given != expected:
        raise TypeError(f"{node.name} expected {expected} for {tuple(names)}, got {given}")


def fold_periods(graph):
    """Replace repeated joins of the same cell with one repeat block.

    50 equal cells need 49 cascade blocks in a row, or one repeat that doubles.
    Named outputs and every other block are kept. The order of solves changes,
    so compare results once on the intended designs.
    """
    powers = {key: (key, 1) for key in graph.inputs}
    replacements = []
    removable = set()
    for node in graph.nodes:
        name = node.name
        if node.op == "cascade" and not node.attrs and len(node.refs) == 2:
            (a, i), (b, j) = [powers[r] for r in node.refs]
            if a == b:
                node = Node(name, "repeat", (a,), {"count": i + j})
        if node.op == "repeat" and set(node.attrs) == {"count"} and len(node.refs) == 1:
            base, n = powers[node.refs[0]]
            count = n * node.attrs["count"]
            node = Node(name, "repeat", (base,), {"count": count})
            powers[name] = (base, count)
            removable.add(name)
        else:
            powers[name] = (name, 1)
        replacements.append(node)
    # Preserve even an unreferenced final branch, e.g. for diagnostics.
    original_refs = {r for n in graph.nodes for r in n.needs}
    used = set(graph.outputs) | (removable - original_refs)
    retained = []
    for node in reversed(replacements):
        if node.name in removable and node.name not in used:
            continue
        used.update(node.needs)
        retained.append(node)
    result = Graph(graph.inputs)
    for node in reversed(retained):
        result.add(node.name, node.op, *node.refs, **node.attrs)
    return result.output(*graph.outputs)
