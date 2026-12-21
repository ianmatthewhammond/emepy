"""Line-oriented JSON interface for local agents. One process per problem."""

import argparse
import json
import sys

from .autodesign import Campaign
from .blueprint import Blueprint
from .fabrication import TileRules
from .targets import ModeTarget
from .experiment import Fundamental


def dispatch(campaign, request):
    """Only built-in verbs are accepted. The coordinator owns policy and physics."""
    if type(request) is not dict:
        raise ValueError("Expected a JSON object")
    op = request.get("op")
    if op == "state":
        return campaign.export()
    if op == "ask":
        return [dict(reason=why, design=d.data()) for why, d in campaign.ask()]
    if op == "best":
        return campaign.best()
    if op == "round":
        return list(campaign.run(1))
    if op in ("optimize", "measure", "binary", "inspect"):
        d = Blueprint(**request["design"])
        campaign.search.validate(d)
        if op == "inspect":
            return json.loads(campaign.models[0].recipe(d).to_json())
        return campaign.submit(request["reason"], d, action=op, parent=request.get("parent"))
    raise ValueError("Unknown operation")


def serve(campaign, source, sink):
    for line in source:
        try:
            answer = dict(ok=True, result=dispatch(campaign, json.loads(line)))
        except (ValueError, KeyError, TypeError, ArithmeticError, RuntimeError) as e:
            answer = dict(ok=False, error=str(e))
        print(json.dumps(answer, allow_nan=False), file=sink, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", help="SQLite file for a single local coordinator")
    parser.add_argument("--odd", action="store_true", help="600 nm TE0 to TE1 task")
    parser.add_argument("--tiles", action="store_true", help="Enforce connectivity on binary masks")
    parser.add_argument("--budget", type=int, default=24)
    args = parser.parse_args()
    seed = Blueprint("shape", [[0.44]], [0.6 if args.odd else 0.8])
    with Campaign(
        seed,
        path=args.ledger,
        objective=ModeTarget() if args.odd else Fundamental(),
        tile_rules=TileRules() if args.tiles else None,
        budget=args.budget,
    ) as campaign:
        serve(campaign, sys.stdin, sys.stdout)


if __name__ == "__main__":
    main()
