"""Compile a device family into a differentiable, auditable TE experiment."""

from dataclasses import asdict, dataclass
from functools import lru_cache
import numpy as np

from .element import ElementTE, Experiment, Mesh
from .graph import Graph, Operation
from .spectral import cascade


@dataclass(frozen=True)
class Fundamental:
    """Minimize 1 - fundamental transmission + weight * fundamental reflection."""

    weight: float = 0.0

    def __post_init__(self):
        if not np.isfinite(self.weight) or self.weight < 0:
            raise ValueError("Expected nonnegative reflection weight")

    def __call__(self, s, left):
        seed = np.zeros_like(s)
        seed[left, 0] = -2 * s[left, 0].conjugate()
        seed[0, 0] = 2 * self.weight * s[0, 0].conjugate()
        return 1 - abs(s[left, 0]) ** 2 + self.weight * abs(s[0, 0]) ** 2, seed

    def config(self):
        return dict(name="fundamental", weight=self.weight)


@dataclass(frozen=True)
class Measurement:
    loss: float
    gradient: tuple
    transmission: float
    reflection: float
    max_power: float
    reciprocity: float
    ports: tuple

    def data(self):
        return asdict(self)


class Evaluator:
    """One experiment and one discretization. Bound caches are local to this instance."""

    def __init__(self, spec=Experiment(), mesh=Mesh(), objective=Fundamental(), *, even=False):
        if even and type(objective) is not Fundamental:
            raise ValueError("Even specialization supports only the fundamental objective")
        self.model = ElementTE(spec, mesh, even=even)
        self.objective = objective
        self._bind = lru_cache(maxsize=32)(self._compile)

    def config(self):
        return dict(
            solver="cubic_te_v1",
            even=self.model.even,
            spec=asdict(self.model.spec),
            mesh=asdict(self.model.mesh),
            objective=self.objective.config(),
        )

    def _layer(self, device, *, index):
        if index == -1 or index == len(device.rows):
            width = self.model.spec.left if index == -1 else self.model.spec.right
            return self.model.section("shape", (width,))
        return self.model.section(device.kind, device.rows[index])

    def _solve(self, device, *parts):
        layers, derivatives = zip(*parts)
        if not layers[0].count or not layers[-1].count:
            raise ArithmeticError("No guided mode")
        return cascade(layers, device.lengths), derivatives[1:-1]

    def _score(self, state):
        sol, _ = state
        return self.objective(sol.s.copy(), sol.layers[0].count)

    def _measure(self, state, score):
        sol, der = state
        loss, seed = score
        if np.ndim(loss) or not np.isrealobj(loss) or not np.isfinite(loss):
            raise ArithmeticError("Invalid scalar objective")
        grad = self.model.pullback(sol, der, seed)
        if not np.isfinite(grad).all() or not np.isfinite(sol.s).all():
            raise ArithmeticError("Nonfinite simulation")
        return Measurement(
            float(loss),
            tuple(map(float, grad)),
            sol.transmission,
            sol.reflection,
            float(np.linalg.norm(sol.s, 2) ** 2),
            float(np.max(abs(sol.s - sol.s.T))),
            (sol.layers[0].count, sol.layers[-1].count),
        )

    def recipe(self, device):
        n = len(device.rows)
        g = Graph({"device": "device"})
        keys = [
            g.add(name, "te_section", "device", index=j - 1)
            for j, name in enumerate(["input_lead", *(f"row_{i}" for i in range(n)), "output_lead"])
        ]
        g.add("waves", "match_and_propagate", "device", *keys)
        g.add("score", "objective", "waves")
        g.add("measurement", "pullback", "waves", "score")
        return g.output("measurement")

    def registry(self, device):
        return {
            "te_section": Operation(("device",), "section", self._layer),
            "match_and_propagate": Operation(
                ("device",) + ("section",) * (len(device.rows) + 2), "solution", self._solve
            ),
            "objective": Operation(("solution",), "score", self._score),
            "pullback": Operation(("solution", "score"), "measurement", self._measure),
        }

    def _compile(self, n):
        from .blueprint import Blueprint

        template = Blueprint("shape", ((1.0,),) * n, (1.0,) * n)
        return self.recipe(template).compile(self.registry(template))

    def __call__(self, device):
        return self._bind(len(device.rows))(device=device)["measurement"]

    def explicit(self, device):
        """Unfused graph for checking all exterior amplitudes of the specialized solve."""
        g = Graph({"device": "device"})

        def modes(d, *, index):
            return self._layer(d, index=index)[0]

        def length(d, *, index):
            return d.lengths[index]

        ops = dict(
            section=Operation(("device",), "modes", modes),
            distance=Operation(("device",), "length", length),
        )
        last = g.add("left", "section", "device", index=-1)
        net = None
        for i in range(len(device.rows) + 1):
            nxt = g.add(f"m{i}", "section", "device", index=i)
            joint = g.add(f"j{i}", "interface", last, nxt)
            net = joint if net is None else g.add(f"join{i}", "star", net, joint)
            if i < len(device.rows):
                z = g.add(f"z{i}", "distance", "device", index=i)
                prop = g.add(f"p{i}", "propagate", nxt, z)
                net = g.add(f"line{i}", "star", net, prop)
            last = nxt
        g.add("exterior", "ports", net)
        return g.output("exterior"), ops
