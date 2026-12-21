"""Physical composition exercises for the EMEPy graph. Lengths are in micrometers."""

from dataclasses import dataclass, asdict
import json

import numpy as np

from emepy.spectral import Modes, cascade, modes


def layer_graph():
    """One finite uniform section between two semi-infinite leads."""
    from emepy.graph import Graph

    g = Graph(dict(left="width", width="width", right="width", length="length"))
    a = g.add("incoming", "section", "left")
    b = g.add("middle", "section", "width")
    c = g.add("outgoing", "section", "right")
    ab = g.add("ab", "interface", a, b)
    bc = g.add("bc", "interface", b, c)
    phase = g.add("phase", "propagate", b, "length")
    half = g.add("half", "star", ab, phase)
    full = g.add("full", "star", half, bc)
    ports = g.add("ports", "ports", full)
    g.add("power", "power", ports)
    return g.output("ports", "power")


@dataclass(frozen=True)
class Traces:
    beta: np.ndarray
    e: np.ndarray
    h: np.ndarray
    count: int
    trace_space: tuple


def provider(model):
    from emepy.graph import Operation

    def section(width):
        m = model.modes(width)
        # All layers share the same transverse coordinates and boundary
        # problem, although their material and modal matrices can differ.
        return Traces(m.beta, m.e, m.h, m.count, (type(model).__name__, revision(model)))

    return {"section": Operation(("width",), "modes", section)}


def revision(model):
    """Include every fixed setting as well as the code revision in the cache context."""
    return json.dumps(
        dict(recipe="bridge-v1", model=type(model).__name__, settings=asdict(model)),
        sort_keys=True,
        allow_nan=False,
    )


@dataclass(frozen=True)
class Grating:
    """Normal-incidence TE RCWA in a periodic box.

    A cladding-filled slit runs through the high-index film. Width equals
    period for a uniform cladding lead. Width zero denotes unetched film.
    The exposed real basis is [constant, cos(1), sin(1), cos(2), sin(2), ...].
    """

    harmonics: int = 7
    period: float = 1.25
    wavelength: float = 1.55
    core: float = 2.10
    clad: float = 1.45
    center: float = 0.08

    def __post_init__(self):
        values = np.asarray([self.period, self.wavelength, self.core, self.clad, self.center])
        if not np.isrealobj(values) or not np.isfinite(values).all() or np.any(values[:-1] <= 0):
            raise ValueError("Invalid real lossless grating")
        if not isinstance(self.harmonics, int) or self.harmonics < 1:
            raise ValueError("Need positive integer harmonic count")
        edge = self.clad * self.period / self.wavelength
        if abs(edge - round(edge)) <= 1e-9:
            raise ValueError("Lead order at cutoff")
        if self.harmonics < int(edge):
            raise ValueError("Increase harmonic count to include all traveling orders")

    @property
    def k(self):
        return 2 * np.pi / self.wavelength

    def orders(self):
        return np.r_[0, np.repeat(np.arange(1, self.harmonics + 1), 2)]

    def operators(self, width, *, derivative=False):
        if not np.isrealobj(width) or not 0 <= width <= self.period:
            raise ValueError("Slit width outside the period")
        n = self.harmonics
        dim = 2 * n + 1
        indices = np.arange(-n, n + 1)
        delta = indices[:, None] - indices
        # Fourier coefficients of the slit indicator or its moving walls.
        q = delta / self.period
        coef = np.exp(-2j * np.pi * self.center * q) / self.period
        coef *= np.cos(np.pi * q * width) if derivative else width * np.sinc(q * width)
        # Use a real orthonormal basis for unconjugated reciprocity.
        u = np.zeros((dim, dim), complex)
        u[n, 0] = 1
        for j in range(1, n + 1):
            u[n + j, 2 * j - 1 : 2 * j + 1] = np.array([1, -1j]) / np.sqrt(2)
            u[n - j, 2 * j - 1 : 2 * j + 1] = np.array([1, 1j]) / np.sqrt(2)
        aperture = (u.conj().T @ coef @ u).real
        contrast = self.k * (self.clad**2 - self.core**2) * aperture
        if derivative:
            return np.zeros_like(aperture), contrast
        kx = 2 * np.pi / self.period * self.orders()
        return self.k * np.eye(dim), np.diag(self.k * self.core**2 - kx**2 / self.k) + contrast

    def modes(self, width):
        if width != self.period:
            return modes(*self.operators(width))
        # Fix both phase and orientation of each degenerate lead pair.
        kx = 2 * np.pi / self.period * self.orders()
        beta = np.sqrt((self.k * self.clad) ** 2 - kx**2 + 0j)
        e = np.diag(np.sqrt(self.k / np.abs(beta))).astype(complex)
        return Modes(beta, e, e * (beta / self.k))

    def solve(self, widths, lengths):
        return cascade([self.modes(w) for w in widths], lengths)

    def signed(self, coefficients):
        """Normal-incidence outgoing signed order amplitudes, -M through M."""
        m = int(self.clad * self.period / self.wavelength)
        if np.shape(coefficients) != (2 * m + 1,):
            raise ValueError("Expected all traveling orders on one side")
        c, s = coefficients[1::2], coefficients[2::2]
        return np.r_[(c + 1j * s)[::-1] / np.sqrt(2), coefficients[0], (c - 1j * s) / np.sqrt(2)]


def yee_step(state, *, courant):
    """One lossless 1D Maxwell step for periodic vacuum with c=1."""
    if not 0 < courant <= 1:
        raise ValueError("Courant number must lie in (0, 1]")
    state = np.asarray(state)
    if state.ndim != 2 or state.shape[0] != 2 or state.shape[1] < 3:
        raise ValueError("Expected two staggered fields of the same length")
    e, h = state
    h = h - courant * (np.roll(e, -1) - e)
    e = e - courant * (h - np.roll(h, 1))
    return np.stack([e, h])


def yee_graph(count, courant):
    from emepy.graph import Graph, Operation

    step = Graph({"u": "yee"})
    step.add("next_state", "leapfrog", "u", courant=courant)
    step.output("next_state")
    g = Graph({"initial": "yee"})
    g.add("final", "loop", "initial", body=step, count=count)
    return g.output("final"), {"leapfrog": Operation(("yee",), "yee", yee_step)}


def direct_orders(grating, width, length, nx, nz):
    """Independent scalar FDFD control. Cell centers, Dirichlet-to-Neumann leads.

    The sparse interior stencil and periodic wrap use neither modal matching
    nor the grating's material matrices. The exterior sine dispersion is
    that of the centered stencil. Return reflected and transmitted signed
    amplitudes normalized by longitudinal flux at the two film faces.
    """
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    period, center = grating.period, grating.center
    m = int(grating.clad * period / grating.wavelength)
    if nx < 2 * m + 3 or nz < 1 or length <= 0 or not 0 <= width <= period:
        raise ValueError("Invalid grid or grating dimensions")
    dx, dz = period / nx, length / nz
    x = (np.arange(nx) + 0.5) * dx - period / 2
    # Exact fraction occupied by the periodic slit in each cell.
    centered = (center + period / 2) % period - period / 2
    fill = np.zeros_like(x)
    for c in centered + period * np.arange(-1, 2):
        fill += (
            np.maximum(
                0, np.minimum(x + dx / 2, c + width / 2) - np.maximum(x - dx / 2, c - width / 2)
            )
            / dx
        )
    k = 2 * np.pi / grating.wavelength
    material = grating.core**2 + (grating.clad**2 - grating.core**2) * fill
    eps = np.pad(np.tile(material, (nz, 1)), ((1, 1), (0, 0)), constant_values=grating.clad**2)
    harmonic = np.fft.fftfreq(nx) * nx
    kx = 2 * np.sin(np.pi * harmonic / nx) / dx
    q = 2 * np.arcsin(0.5 * dz * np.sqrt((k * grating.clad) ** 2 - kx**2 + 0j))
    if np.count_nonzero(q.imag == 0) != 2 * m + 1:
        raise ValueError("Refine mesh or move away from a diffraction threshold")
    fourier = np.exp(2j * np.pi * np.outer(x / period, harmonic)) / np.sqrt(nx)
    phase = np.exp(1j * q)
    end = (fourier * phase) @ fourier.conj().T
    tx = sparse.diags([1.0, 1.0, -2.0, 1.0, 1.0], [-nx + 1, -1, 0, 1, nx - 1], shape=(nx, nx))
    tz = sparse.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(nz + 2, nz + 2))
    system = sparse.kron(tz, sparse.eye(nx)) + (dz / dx) ** 2 * sparse.kron(sparse.eye(nz + 2), tx)
    system += sparse.diags((k * dz) ** 2 * eps.ravel())
    system += sparse.block_diag([end, sparse.csr_matrix((nx * nz,) * 2), end])
    rhs = np.zeros(nx * (nz + 2), complex)
    rhs[:nx] = fourier[:, 0] * (phase[0] - 1 / phase[0])
    field = spsolve(system.tocsc(), rhs).reshape(nz + 2, nx)

    orders = np.arange(-m, m + 1)
    normalized = np.sqrt(np.sin(q[orders]) / np.sin(q[0])) * np.exp(-0.5j * (q[orders] + q[0]))
    return tuple(
        normalized * (fourier[:, orders].conj().T @ wave)
        for wave in (field[0] - fourier[:, 0], field[-1])
    )


def aliasing_control(path, *, phase_guard):
    """Exercise a real optical ambiguity. Exact midpoint queries check predictions."""
    from emepy.graph_learning import PowerOracle

    model = Grating(5, core=3.47)
    graph = layer_graph().output("power")
    ops = provider(model)
    half_wave = model.wavelength / (2 * model.core)
    # A conservative, physics-informed locality scale for this layer.
    # High-Q cavities may need much finer sampling.
    oracle = PowerOracle(
        graph,
        "length",
        path,
        revision=revision(model),
        atol=1e-6,
        span=half_wave / 2 if phase_guard else 1.0,
        audit_every=2,
        ops=ops,
    )
    for units in (1.0, 2.0, 3.0, 4.0, 2.5, 2.49, 2.51):
        p = dict(left=model.period, right=model.period, width=1.0e-6, length=units * half_wave)
        decision = oracle.ask(**p)
        reference = graph.run(ops=ops, **p)["power"]
        yield dict(guard=phase_guard, half_waves=units, reference=reference, **asdict(decision))


def yee_mode(n, index, courant, count=0):
    """Closed-form discrete plane wave with the H half-time and half-cell offset."""
    kx = 2 * np.pi * index / n
    omega = 2 * np.arcsin(courant * np.sin(kx / 2))
    x = np.arange(n)
    return np.stack(
        [np.cos(kx * x - omega * count), np.cos(kx * (x + 0.5) - omega * (count - 0.5))]
    )


def main():
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from emepy.graph import Graph
    from emepy.vector import Vector
    from emepy.spectral import Strip, sensitivity

    def emit(kind, **values):
        print(json.dumps({"case": kind, **values}), flush=True)

    graph = Graph.from_json(layer_graph().to_json())
    for model, w, l in [
        (Strip(order=(5, 4)), [0.46, 0.54, 0.46], 0.159),
        (Vector(order=(7, 6), box=(1.6, 1.4)), [0.46, 0.54, 0.46], 0.159),
        (Vector(order=(9, 8), box=(1.6, 1.4)), [0.46, 0.54, 0.46], 0.159),
        (Grating(7), [1.25, 0.50, 1.25], 0.26),
    ]:
        compiled = graph.compile(provider(model))

        def run(x, y):
            return compiled(left=w[0], width=x, right=w[2], length=y)

        result = run(w[1], l)
        direct = model.solve(w, [l])
        g = sensitivity(model, w, [l])
        h = 1e-6
        dw = (run(w[1] + h, l)["power"] - run(w[1] - h, l)["power"]) / (2 * h)
        dl = (run(w[1], l + h)["power"] - run(w[1], l - h)["power"]) / (2 * h)
        err = np.max(abs(result["ports"].s - direct.s))
        np.testing.assert_allclose([dw, dl], [g.widths[0], g.lengths[0]], atol=1e-7, rtol=0)
        assert err < 1e-9
        emit(
            "matching",
            provider=type(model).__name__,
            settings=asdict(model),
            T=result["power"],
            max_s_error=err,
            dwidth=g.widths[0],
            fd_width=dw,
            dlength=g.lengths[0],
            fd_length=dl,
        )

    for n in [2, 4, 8, 12, 20, 32]:
        m = Grating(n)
        r = graph.run(ops=provider(m), left=m.period, right=m.period, width=0.5, length=0.26)
        out = r["ports"].s[:, 0]
        signed = np.stack([m.signed(o) for o in np.split(out, 2)])
        emit(
            "rcwa",
            harmonics=n,
            T=r["power"],
            power=(abs(signed) ** 2).tolist(),
            balance=abs(np.linalg.norm(out) ** 2 - 1),
        )

    for n in [32, 64, 128]:
        fd = np.asarray(direct_orders(m, 0.5, 0.26, n, n // 4))
        error = np.max(abs(fd - signed))
        emit("direct", nx=n, nz=n // 4, T=abs(fd[1, 1]) ** 2, max_amp_error=error)
    assert error < 4e-4
    with TemporaryDirectory() as temp:
        for flag in [False, True]:
            for data in aliasing_control(Path(temp) / f"test-{flag}.sqlite", phase_guard=flag):
                emit("aliasing", **data)

    loop, ops = yee_graph(1024, 0.75)
    u = Graph.from_json(loop.to_json()).run(ops=ops, initial=yee_mode(64, 5, 0.75))["final"]
    error = np.max(abs(u - yee_mode(64, 5, 0.75, 1024)))
    assert error < 1e-10
    emit("yee", steps=1024, max_field_error=error)


if __name__ == "__main__":
    main()
