"""Typed, data-only recipes for composing photonic algorithms.

Graph descriptions name operations. Only explicitly registered Python code
executes. A graph can itself be an operation, or the body of a fixed loop.
"""

from copy import deepcopy
from dataclasses import dataclass
from inspect import signature
import json
from typing import Callable

import numpy as np

from . import network, spectral


@dataclass(frozen=True)
class Operation:
    """Signature and trusted implementation. Attributes become keyword arguments."""

    inputs: tuple[str, ...]
    output: str
    fn: Callable


@dataclass(frozen=True)
class Node:
    name: str
    op: str
    refs: tuple[str, ...]
    attrs: dict


@dataclass(frozen=True)
class Network:
    """A matrix including internal channels and its two port bases.

    Use mode objects for physical bases and integer counts for an abstract
    circuit with externally guaranteed ordering and normalization.
    """

    s: np.ndarray
    left: object
    right: object


@dataclass(frozen=True)
class Ports:
    """A matrix restricted to open external ports, left channels first."""

    s: np.ndarray
    left: int
    right: int


def _size(side):
    if isinstance(side, (int, np.integer)) and not isinstance(side, bool):
        if side <= 0:
            raise ValueError("Need positive circuit port counts")
        return int(side)
    if not hasattr(side, "beta"):
        raise TypeError("Expected a modal basis or integer channel count")
    return len(side.beta)


def _count(side):
    return int(side.count) if hasattr(side, "beta") else _size(side)


def _match(a, b):
    if a is b:
        return
    if not hasattr(a, "beta") and not hasattr(b, "beta") and _size(a) == _size(b):
        return
    raise ValueError("Incompatible port bases. Share a modes node or insert an interface")


def _interface(l, r):
    if l is not r and (
        getattr(l, "trace_space", None) is None or l.trace_space != getattr(r, "trace_space", None)
    ):
        raise ValueError("Incompatible trace spaces. Match transverse basis, grid and wavelength")
    if _size(l) != _size(r):
        raise ValueError("Trace spaces must have the same dimension")
    return Network(spectral.interface(l, r), l, r)


def _propagate(m, length):
    phase = np.exp(1j * m.beta * length)
    return Network(network.through(len(phase)) * np.tile(phase, 2), m, m)


def _star(a, b):
    _match(a.right, b.left)
    return Network(network.star(a.s, b.s, _size(a.right)), a.left, b.right)


def _repeat(cell, *, count):
    """Closed-cell power by binary doubling. The return junction is explicit."""
    _match(cell.left, cell.right)
    out = None
    while count:
        if count & 1:
            out = cell if out is None else _star(out, cell)
        count >>= 1
        if count:
            cell = _star(cell, cell)
    return out


def _ports(net):
    n, m = _count(net.left), _count(net.right)
    if min(n, m) < 1:
        raise ValueError("No open channel in a lead")
    idx = np.r_[:n, _size(net.left) + np.arange(m)]
    return Ports(net.s[np.ix_(idx, idx)], n, m)


def _power(ports, *, source=0, target=None):
    if target is None:
        target = ports.left
    if any(type(k) is not int or not 0 <= k < len(ports.s) for k in (source, target)):
        raise ValueError("Unknown external port")
    return float(abs(ports.s[target, source]) ** 2)


@dataclass(frozen=True)
class _StripModes(spectral.Modes):
    trace_space: tuple


def _modes(width, **attrs):
    model = spectral.Strip(**attrs)
    m = model.modes(width)
    marker = ("strip", tuple(model.order), tuple(model.box), model.wavelength)
    return _StripModes(m.beta, m.e, m.h, marker)


_BUILTINS = {
    "modes": Operation(("width",), "modes", _modes),
    "interface": Operation(("modes", "modes"), "network", _interface),
    "propagate": Operation(("modes", "length"), "network", _propagate),
    "star": Operation(("network", "network"), "network", _star),
    "repeat": Operation(("network",), "network", _repeat),
    "ports": Operation(("network",), "ports", _ports),
    "power": Operation(("ports",), "power", _power),
}


def _check(kind, value):
    if kind in ("width", "length", "power"):
        x = np.asarray(value)
        if (
            x.ndim
            or x.dtype.kind not in "iuf"
            or not np.isfinite(x)
            or x < 0
            or (kind == "width" and x == 0)
        ):
            raise ValueError(f"Invalid scalar {kind}")
    elif kind == "modes":
        n = _size(value)
        if (
            not hasattr(value, "beta")
            or n < 1
            or np.shape(value.beta) != (n,)
            or value.e.shape != (n, n)
            or value.h.shape != (n, n)
            or not 0 <= value.count <= n
            or not all(np.isfinite(x).all() for x in (value.beta, value.e, value.h))
        ):
            raise ValueError("Need finite complete modal traces")
    elif kind in ("network", "ports"):
        if not isinstance(value, Network if kind == "network" else Ports):
            raise TypeError(f"Expected a {kind} value")
        n = _size(value.left) + _size(value.right)
        if np.shape(value.s) != (n, n) or not np.isfinite(value.s).all():
            raise ValueError("Matrix shape or entries incompatible with the declared ports")


def _name(name):
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError(f"Invalid graph name {name!r}")
    return name


def _encode(obj):
    return json.dumps(obj, allow_nan=False, separators=(",", ":"))


def _loop(body, count, ops):
    if len(body.outputs) != 1 or not body.inputs:
        raise ValueError("Loop body needs a state input and one state output")
    op = body.operation(ops)
    if op.inputs[0] != op.output:
        raise TypeError("Loop must preserve the state type")

    def invoke(state, *fixed):
        for _ in range(count):
            state = op.fn(state, *fixed)
        return state

    return Operation(op.inputs, op.output, invoke)


class Graph:
    """Builder for a topologically ordered, typed graph with named values."""

    def __init__(self, inputs):
        self.inputs = {_name(k): _name(v) for k, v in inputs.items()}
        self.nodes = ()
        self.outputs = ()

    def add(self, name, op, *refs, **attrs):
        """Add one operation. Every positional edge must already exist."""
        names = set(self.inputs) | {n.name for n in self.nodes}
        if _name(name) in names:
            raise ValueError(f"Duplicate graph name {name}")
        if not all(_name(r) in names for r in refs):
            raise ValueError(f"Unknown or forward edge in {name}")
        if op in ("repeat", "loop"):
            count = attrs.get("count")
            if type(count) is not int or count < int(op == "repeat"):
                raise ValueError(f"Invalid {op} count")
        if op == "loop":
            if set(attrs) != {"body", "count"} or not isinstance(attrs["body"], Graph):
                raise ValueError("Expected loop body Graph and count")
            attrs = deepcopy(attrs)
        else:
            attrs = json.loads(_encode(attrs))
        self.nodes += (Node(name, _name(op), tuple(refs), attrs),)
        return name

    def output(self, *refs):
        names = set(self.inputs) | {n.name for n in self.nodes}
        if not refs or len(set(refs)) != len(refs) or any(_name(k) not in names for k in refs):
            raise ValueError("Expected distinct output names present in graph")
        self.outputs = tuple(refs)
        return self

    def _plan(self, ops):
        if not self.outputs:
            raise ValueError("Declare graph outputs first")
        registry = {**_BUILTINS, **(ops or {})}
        kinds = dict(self.inputs)
        plan = []
        for node in self.nodes:
            attrs = deepcopy(node.attrs)
            if node.op in ("loop", "repeat"):
                count = attrs.get("count")
                if type(count) is not int or count < int(node.op == "repeat"):
                    raise ValueError("Invalid loop or repeat count")
            if node.op == "loop":
                op = _loop(**attrs, ops=ops)
                attrs = {}
            else:
                if node.op not in registry:
                    raise ValueError(f"Unregistered operation {node.op}")
                op = registry[node.op]
            kinds_in = tuple(kinds[x] for x in node.refs)
            if kinds_in != op.inputs:
                raise TypeError(f"{node.name} expected {op.inputs}, got {kinds_in}")
            signature(op.fn).bind(*node.refs, **attrs)
            kinds[node.name] = _name(op.output)
            plan.append((node, op, attrs))
        return plan, kinds

    def _bind(self, ops):
        plan, kinds = self._plan(ops)
        inputs = self.inputs.copy()
        outputs = self.outputs

        def run(**values):
            if values.keys() != inputs.keys():
                raise ValueError(f"Expected inputs {tuple(inputs)}")
            for name, kind in inputs.items():
                _check(kind, values[name])
            for node, op, attrs in plan:
                value = op.fn(*(values[k] for k in node.refs), **attrs)
                _check(kinds[node.name], value)
                values[node.name] = value
            return {name: values[name] for name in outputs}

        return run, kinds

    def compile(self, ops=None):
        """Bind operations and validate all edge types before the first solve."""
        return self._bind(ops)[0]

    def run(self, ops=None, **values):
        return self.compile(ops)(**values)

    def operation(self, ops=None):
        """Embed a single-output graph as an operation in another graph."""
        if len(self.outputs) != 1:
            raise ValueError("Graph operation needs exactly one output")
        fn, types = self._bind(ops)
        names = tuple(self.inputs)
        (key,) = self.outputs

        def call(*args):
            return fn(**dict(zip(names, args, strict=True)))[key]

        return Operation(tuple(self.inputs.values()), types[key], call)

    def _data(self):
        nodes = []
        for node in self.nodes:
            attrs = node.attrs
            if node.op == "loop":
                attrs = dict(attrs, body=attrs["body"]._data())
            nodes.append(dict(name=node.name, op=node.op, refs=list(node.refs), attrs=attrs))
        return dict(
            schema=1, inputs=list(self.inputs.items()), nodes=nodes, outputs=list(self.outputs)
        )

    def to_json(self):
        """Only the recipe is serialized. No function, data array or cache path."""
        return _encode(self._data())

    @classmethod
    def _load(cls, d):
        if set(d) != {"schema", "inputs", "nodes", "outputs"} or d["schema"] != 1:
            raise ValueError("Unknown graph schema")
        if (
            not isinstance(d["inputs"], list)
            or not isinstance(d["nodes"], list)
            or not isinstance(d["outputs"], list)
            or any(not isinstance(x, list) or len(x) != 2 for x in d["inputs"])
        ):
            raise ValueError("Expected input pairs, a node list and an output list")
        inputs = dict(d["inputs"])
        if len(inputs) != len(d["inputs"]):
            raise ValueError("Repeated input")
        graph = cls(inputs)
        for row in d["nodes"]:
            if set(row) != {"name", "op", "refs", "attrs"}:
                raise ValueError("Invalid node record")
            if not isinstance(row["refs"], list) or not isinstance(row["attrs"], dict):
                raise ValueError("Expected a list of incoming edges and named attributes")
            attrs = row["attrs"]
            if row["op"] == "loop":
                attrs = dict(attrs, body=cls._load(attrs["body"]))
            graph.add(row["name"], row["op"], *row["refs"], **attrs)
        return graph.output(*d["outputs"])

    @classmethod
    def from_json(cls, text):
        return cls._load(json.loads(text))


def fold_periods(graph):
    """Rewrite repeated self-cascades into closed-cell powers.

    This targets the builtin star and repeat semantics. Never override those
    operations on rewritten graphs. Keep every custom node and explicit
    intermediate output. The changed order of solves warrants a numerical
    comparison on the intended design domain before deployment.
    """
    powers = {key: (key, 1) for key in graph.inputs}
    replacements = []
    removable = set()
    for node in graph.nodes:
        name = node.name
        if node.op == "star" and not node.attrs and len(node.refs) == 2:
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
    original_refs = {r for n in graph.nodes for r in n.refs}
    used = set(graph.outputs) | (removable - original_refs)
    retained = []
    for node in reversed(replacements):
        if node.name in removable and node.name not in used:
            continue
        used.update(node.refs)
        retained.append(node)
    result = Graph(graph.inputs)
    for node in reversed(retained):
        result.add(node.name, node.op, *node.refs, **node.attrs)
    return result.output(*graph.outputs)
