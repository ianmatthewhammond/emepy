"""Reproduce the planar autodesign. Run with an empty output directory."""

from pathlib import Path
import json
from emepy.autodesign import Blueprint, Campaign, Search


def run(folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=False, parents=True)
    seed = Blueprint("shape", [[0.44]], [0.8])
    with Campaign(seed, path=folder / "study.db", budget=11, search=Search(batch=2, steps=5)) as c:

        def show(r):
            v = r["estimates"][-1]
            print(
                r["id"],
                r["reason"],
                v["transmission"],
                v["reflection"],
                r["flags"],
                r["seconds"],
                flush=True,
            )

        show(c.records[0])
        for r in c.run(4):
            show(r)
        relaxed = min(
            (r for r in c.records if r["relaxed"]), key=lambda r: r["estimates"][-1]["loss"]
        )
        d = Blueprint(**relaxed["design"])
        show(
            c.submit(
                "threshold material", c.search.project(d), action="measure", parent=relaxed["id"]
            )
        )
        show(c.submit("improve binary tiles", d, action="binary", parent=relaxed["id"]))
        for name, data in [
            ("ledger", c.export()),
            ("winner", c.best()["design"]),
            ("relaxed", relaxed["design"]),
        ]:
            (folder / (name + ".json")).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
