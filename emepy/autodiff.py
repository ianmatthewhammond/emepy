"""Optional array and SAX backends. No JAX import until a model is built."""

import numpy as np


def _jax():
    import jax
    import jax.numpy as jnp

    if not jax.config.x64_enabled:
        raise RuntimeError("Set JAX_ENABLE_X64=1 before starting Python for EME derivatives")
    return jax, jnp


def _star(xp, a, b, n):
    """One Redheffer product on arrays, with static port dimensions."""
    l = len(a) - n
    rr, ll = a[l:, l:], b[:n, :n]
    rhs = xp.concatenate((a[l:, :l], rr @ b[:n, n:]), axis=1)
    d = xp.eye(n) - rr @ ll
    f = rhs / d if n == 1 else xp.linalg.solve(d, rhs)
    g = ll @ f + xp.pad(b[:n, n:], ((0, 0), (l, 0)))
    return xp.concatenate(
        (
            a[:l, l:] @ g + xp.pad(a[:l, :l], ((0, 0), (0, len(b) - n))),
            b[n:, :n] @ f + xp.pad(b[n:, n:], ((0, 0), (l, 0))),
        ),
        axis=0,
    )


def _repeat(xp, s, n, count):
    out = None
    while count:
        if count & 1:
            out = s if out is None else _star(xp, out, s, n)
        count >>= 1
        if count:
            s = _star(xp, s, s, n)
    return out


def _phase(xp, beta, length):
    t = xp.diag(xp.exp(1j * beta * length))
    z = xp.zeros_like(t)
    return xp.block([[z, t], [t, z]])


def _matrix_dict(s, ports):
    return {(a, b): s[i, j] for i, a in enumerate(ports) for j, b in enumerate(ports)}


def _sax_lengths(betas, joins, back, periods, backend):
    import sax

    _, jnp = _jax()
    models = {}
    names = {}
    wires = {}
    params = {}

    def component(matrix, names):
        def frozen():
            return _matrix_dict(jnp.asarray(matrix), names)

        return frozen

    def guide(beta, names):
        def propagation(length=0.0):
            return _matrix_dict(_phase(jnp, jnp.asarray(beta), length), names)

        return propagation

    pieces = []
    for i, beta in enumerate(betas):
        if i:
            pieces.append((joins[i - 1], len(betas[i - 1]), None))
        pieces.append((beta, len(beta), i))
    if periods > 1:
        pieces += [(back, len(betas[-1]), None), *pieces] * (periods - 1)
    for i, (data, n, index) in enumerate(pieces):
        k = f"p{i}"
        m = len(data) - n if index is None else n
        labels = [f"left{j}" for j in range(n)] + [f"right{j}" for j in range(m)]
        names[k] = k
        if index is None:
            models[k] = component(data, labels)
        else:
            models[k] = guide(data, labels)
            params[k] = index
        if i:
            for j in range(n):
                wires[f"p{i-1},right{j}"] = f"{k},left{j}"
    ends = {f"left{j}": f"p0,left{j}" for j in range(len(betas[0]))}
    ends.update({f"right{j}": f"{k},right{j}" for j in range(len(betas[-1]))})
    ckt = sax.circuit(
        netlist=dict(instances=names, connections=wires, ports=ends),
        models=models,
        backend=backend,
        return_type="sdict",
    )[0]

    def evaluate(lengths):
        return ckt(**{k: dict(length=lengths[index]) for k, index in params.items()})

    return evaluate


def length_model(eme, *, backend="jax"):
    """SAX callable with live shared layer lengths and frozen transverse modes.

    The JAX backend uses binary doubling. 'fg' selects explicit SAX
    connections. Exposed ports omit buffer modes, which still propagate internally.
    Invalid traced lengths and off-design wavelength queries produce NaN.
    """
    if backend == "klu":
        raise ValueError("KLU failed complex gradient validation. Use jax or fg for live models.")
    if backend not in ("jax", "fg"):
        raise ValueError("Use jax or fg")
    _, jnp = _jax()
    eme.s_parameters()
    betas = [np.array(s.beta, copy=True) for s in eme.parts[::2]]
    joins = [np.array(s.s_params[0], copy=True) for s in eme.parts[1::2]]
    count = int(eme.num_periods)
    back = None if count == 1 else np.array(eme.return_join.s_params[0], copy=True)
    nl, nr = eme.network.left_ports, eme.network.right_ports
    ports = [f"left{i}" for i in range(nl)] + [f"right{i}" for i in range(nr)]
    idx = np.r_[:nl, len(betas[0]) + np.arange(nr)]
    default = np.asarray([p.length for p in eme.parts[::2]], float)
    wavelength = float(eme.wavelength)
    explicit = None if backend == "jax" else _sax_lengths(betas, joins, back, count, backend)

    def component(wl=wavelength, lengths=default):
        lengths = jnp.asarray(lengths)
        if lengths.shape != default.shape or jnp.iscomplexobj(lengths):
            raise ValueError("Need one real length per layer in the base period")
        if explicit is not None:
            full = explicit(lengths)
            d = {(a, b): full.get((a, b), 0j) for a in ports for b in ports}
        else:
            cell = _phase(jnp, jnp.asarray(betas[0]), lengths[0])
            for k, junction in enumerate(joins, 1):
                cell = _star(jnp, cell, jnp.asarray(junction), len(betas[k - 1]))
                cell = _star(
                    jnp, cell, _phase(jnp, jnp.asarray(betas[k]), lengths[k]), len(betas[k])
                )
            if count > 1:
                period = _star(jnp, cell, jnp.asarray(back), len(betas[-1]))
                cell = _star(
                    jnp, _repeat(jnp, period, len(betas[0]), count - 1), cell, len(betas[0])
                )
            d = _matrix_dict(cell[np.ix_(idx, idx)], ports)
        valid = (jnp.asarray(wl) == wavelength) & jnp.all(jnp.isfinite(lengths) & (lengths >= 0))
        return {k: jnp.where(valid, v, jnp.nan + 0j) for k, v in d.items()}

    return component


def lower(graph, *, example, dynamic=("length",), ops=None):
    """Specialize a typed graph on fixed modes. Trace only live propagation lengths.

    The callable takes exactly the dynamic names as keywords, returning arrays
    for ports or networks and scalars for power. Static nodes run once. Custom
    operations may provide modes but cannot silently replace dynamic kernels.
    """
    from .graph import _BUILTINS, _check, _size, _count
    from copy import deepcopy

    _, xp = _jax()
    plan, kinds = graph._plan(ops)
    dynamic = tuple(dynamic)
    if set(example) != set(graph.inputs) or any(graph.inputs.get(k) != "length" for k in dynamic):
        raise ValueError("Example must bind every input and dynamic inputs must be lengths")
    sample = deepcopy(dict(example))
    for k, kind in graph.inputs.items():
        _check(kind, sample[k])
    live = set(dynamic)
    steps = []
    outputs = tuple(graph.outputs)
    for node, op, attrs in plan:
        a = [sample[k] for k in node.refs]
        if live.intersection(node.refs) and op is not _BUILTINS.get(node.op):
            raise ValueError(f"Unsupported dynamic operation {node.op}")
        result = op.fn(*a, **attrs)
        _check(kinds[node.name], result)
        sample[node.name] = result
        if not live.intersection(node.refs):
            continue
        live.add(node.name)
        if node.op == "propagate":
            beta = xp.asarray(a[0].beta)
            fn = lambda m, x, beta=beta: _phase(xp, beta, x)
        elif node.op == "star":
            fn = lambda l, r, n=_size(a[0].right): _star(xp, l, r, n)
        elif node.op == "repeat":
            fn = lambda s, n=_size(a[0].left), c=attrs["count"]: _repeat(xp, s, n, c)
        elif node.op == "ports":
            ix = np.r_[: _count(a[0].left), _size(a[0].left) + np.arange(_count(a[0].right))]
            fn = lambda s, ix=ix: s[np.ix_(ix, ix)]
        elif node.op == "power":
            target = attrs.get("target")
            row = a[0].left if target is None else target
            fn = lambda s, r=row, c=attrs.get("source", 0): xp.abs(s[r, c]) ** 2
        else:
            raise ValueError(f"Unsupported dynamic operation {node.op}")
        steps.append((node.name, node.refs, fn))
    if any(kinds[k] not in ("network", "ports", "power") for k in outputs):
        raise ValueError("Lowering supports network, ports and power outputs")
    static = {
        k: (xp.asarray(v.s) if kinds[k] in ("network", "ports") else v)
        for k, v in sample.items()
        if k not in live
    }

    def evaluate(**params):
        if set(params) != set(dynamic):
            raise ValueError("Pass only the dynamic lengths")
        env = {**static, **params}
        valid = True
        for value in params.values():
            if xp.ndim(value) != 0 or xp.iscomplexobj(value):
                raise ValueError("Use vmap for batched real lengths")
            valid = valid & xp.isfinite(value) & (value >= 0)
        for name, refs, fn in steps:
            env[name] = fn(*(env[k] for k in refs))
        return {k: xp.where(valid, env[k], xp.nan) for k in outputs}

    return evaluate


def vector_model(model, left, right, *, edges=None):
    """Wrap the open Vector CPU solver and its exact complex pullback.

    With fixed leads, call f(widths,lengths), or f(epsilon,lengths) if
    edges=(x_edges,y_edges). The backward pass recomputes the forward
    solution. Only first-order reverse mode is supported.
    """
    from .vector_pixels import PixelSection

    jax, jnp = _jax()
    ports = model.modes(left).count + model.modes(right).count
    output = jax.ShapeDtypeStruct((ports, ports), jnp.complex128)
    if edges is not None:
        x, y = (np.array(a, copy=True) for a in edges)
        shape = (len(x) - 1, len(y) - 1)
    else:
        shape = ()

    def layers(p):
        middle = [PixelSection(x, y, a) for a in p] if edges is not None else list(p)
        return [left, *middle, right]

    def evaluate(p, l):
        return np.asarray(model.solve(layers(np.asarray(p)), np.asarray(l)).s, dtype=np.complex128)

    def pullback(p, l, seed):
        fn = model.pixel_vjp if edges is not None else model.vjp
        a, b = fn(layers(np.asarray(p)), np.asarray(l), np.asarray(seed))
        return np.asarray(a, dtype=float), np.asarray(b, dtype=float)

    @jax.custom_vjp
    def solve(p, l):
        return jax.pure_callback(evaluate, output, p, l, vmap_method="sequential")

    def forward(p, l):
        return solve(p, l), (p, l)

    def backward(inputs, seed):
        p, l = inputs
        spec = tuple(jax.ShapeDtypeStruct(a.shape, a.dtype) for a in inputs)
        return jax.pure_callback(pullback, spec, p, l, seed, vmap_method="sequential")

    solve.defvjp(forward, backward)

    def component(parameters, lengths):
        p, l = map(jnp.asarray, (parameters, lengths))
        if (
            l.ndim != 1
            or not len(l)
            or p.shape != (len(l), *shape)
            or jnp.iscomplexobj(p)
            or jnp.iscomplexobj(l)
        ):
            raise ValueError("Expected real parameters and one length per section")
        return solve(p.astype(jnp.float64), l.astype(jnp.float64))

    return component


def sax_component(matrix, design, *, left_ports, wavelength):
    """Expose a differentiable design -> S callable to SAX and Simphony."""
    _, xp = _jax()
    default = xp.asarray(design)
    size = matrix(default).shape
    if len(size) != 2 or size[0] != size[1] or not 0 < left_ports < size[0]:
        raise ValueError("Expected a square S and valid lead partition")
    ports = [f"left{i}" for i in range(left_ports)] + [
        f"right{i}" for i in range(size[0] - left_ports)
    ]

    def component(wl=wavelength, design=default):
        s = matrix(design)
        return {
            k: xp.where(xp.asarray(wl) == wavelength, v, xp.nan)
            for k, v in _matrix_dict(s, ports).items()
        }

    return component


def lower_arrays(graph, ops):
    """Lower a typed recipe of pure array operations and fixed loops to JAX.

    Each non-loop node needs an explicit, JAX-compatible Operation in ops.
    Static attributes come from the recipe. Loop state can be any pytree
    with invariant shapes and dtypes. No training, file I/O or host models.
    """
    jax, _ = _jax()
    plan, _ = graph._plan(ops)
    inputs, outputs = tuple(graph.inputs), tuple(graph.outputs)
    program = []

    def scan(body, count):
        run = lower_arrays(body, ops)
        names = tuple(body.inputs)
        result = body.outputs[0]

        def invoke(state, *params):
            def step(carry, _):
                args = dict(zip(names, (carry, *params)))
                return run(**args)[result], None

            return jax.lax.scan(step, state, None, length=count)[0]

        return invoke

    for node, op, attrs in plan:
        if node.op == "loop":
            fn = scan(**node.attrs)
        else:
            if node.op not in ops:
                raise ValueError(f"Provide a pure JAX operation for {node.op}")
            fn = op.fn
        program.append((node.name, fn, node.refs, attrs))

    def run(**values):
        if set(values) != set(inputs):
            raise ValueError(f"Expected inputs {inputs}")
        for name, fn, edges, attrs in program:
            values[name] = fn(*(values[e] for e in edges), **attrs)
        return {name: values[name] for name in outputs}

    return run
