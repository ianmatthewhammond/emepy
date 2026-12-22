import asyncio
import json
import subprocess
import sys

import pytest

from emepy.agent import EXAMPLES, handle, handle_within

pytestmark = pytest.mark.fast


def ask(op, **arguments):
    """Everything crosses the boundary as JSON text, as it would for an agent."""
    reply = json.loads(json.dumps(handle(json.loads(json.dumps(dict(op=op, **arguments)))), allow_nan=False))
    return reply["answer"] if reply["ok"] else reply["error"]


def test_examples_run_and_report_trust():
    for name in ("taper", "custom_solver"):
        example = ask("examples")[name]
        assert ask("check", recipe=example["recipe"])["outputs"] == {"T": "power"}
        answer = ask("run", recipe=example["recipe"], inputs=example["inputs"])
        assert .98 < answer["outputs"]["T"] < 1.002
        # Only the device solve can vouch for itself.
        assert answer["verified"] is (name == "taper")
        assert len(answer["checks"]) == 1


def test_unconverged_and_gaining_solves_are_flagged():
    example = json.loads(json.dumps(EXAMPLES["taper"]))
    example["recipe"]["nodes"][3]["attrs"]["tolerance"] = 1e-9
    answer = ask("run", recipe=example["recipe"], inputs={**example["inputs"], "length": .2})
    assert answer["verified"] is False and answer["checks"][0]["ok"] is False
    assert any("tolerance" in w for w in answer["warnings"])
    gain = dict(schema=1, inputs=[["n", "network"]], outputs=["p"],
                nodes=[dict(name="p", op="ports", refs=["n"], attrs={})])
    from emepy.agent import run
    from emepy.blocks import Network
    import numpy as np
    flagged = run(gain, {"n": Network(1.1 * np.array([[0, 1], [1, 0]]), 1, 1)})
    assert flagged["checks"][0]["ok"] is False and not flagged["verified"]


def test_sweep_reports_its_worst_solve():
    body = json.loads(json.dumps(EXAMPLES["taper"]["recipe"]))
    body["nodes"][2]["attrs"]["slices"] = 1
    recipe = dict(schema=1, inputs=[["wl", "wavelength"], ["a", "width"], ["b", "width"]], outputs=["curve"], nodes=[
        dict(name="curve", op="sweep", refs=["wl", "a", "b"],
             attrs=dict(body={"$graph": body}, over="length", values=[.1, .2, .3]))])
    answer = ask("run", recipe=recipe, inputs=dict(wl=1.55, a=.5, b=.55))
    assert len(answer["outputs"]["curve"]["T"]) == 3
    (check,) = answer["checks"]
    assert check["node"] == "curve/solved" and check["solves"] == 3 and answer["verified"] is check["ok"]


def test_design_from_discovery_alone():
    """Choose blocks from the catalog, then solve a device that no example shows."""
    assert "vector_modes" in ask("blocks", accepts="section")
    assert ask("blocks", produces="result")["solve"]["options"]["tolerance"]["default"] == .005
    core = dict(y=[-.11, .11], index=3.48)
    pair = dict(background=1.44, blocks=[dict(x=[-.6, -.15], **core), dict(x=[.15, .6], **core)])
    recipe = dict(schema=1, inputs=[["d", "device"]], outputs=["r", "q"], nodes=[
        dict(name="r", op="solve", refs=["d"], attrs=dict(tolerance=.02, excitation="te0")),
        dict(name="q", op="uncertainty", refs=["r"], attrs={})])
    answer = ask("run", recipe=recipe, inputs=dict(d=dict(sections=[pair] * 3, lengths=[1.0])))
    assert answer["verified"] and answer["outputs"]["q"]["converged"]
    assert answer["outputs"]["r"]["ports"][0] == "left@0"


def test_errors_are_answers():
    assert "Choose from" in ask("dance")["message"]
    assert ask("check", recipe={"schema": 9})["type"] == "ValueError"
    wrong = dict(schema=1, inputs=[["w", "width"]], outputs=["x"],
                 nodes=[dict(name="x", op="strip_modes", refs=["w"], attrs=dict(resolution=9))])
    assert "Options of strip_modes" in ask("check", recipe=wrong)["message"]
    wrong["nodes"][0]["attrs"] = {}
    assert ask("run", recipe=wrong, inputs=dict(w=9.0))["notes"] == ["in graph node x (strip_modes)"]
    assert handle("not a request")["ok"] is False


def test_time_limit_and_command_line():
    slow = dict(op="run", recipe=EXAMPLES["taper"]["recipe"], inputs=EXAMPLES["taper"]["inputs"])
    reply = handle_within(slow, .05)
    assert reply["error"]["type"] == "TimeoutError"
    lines = '{"op": "kinds"}\nnot json\n{"op": "help"}\n'
    done = subprocess.run([sys.executable, "-m", "emepy", "--time-limit", "120"], input=lines, text=True,
                          capture_output=True)
    replies = [json.loads(line) for line in done.stdout.splitlines()]
    assert [r["ok"] for r in replies] == [True, False, True] and done.returncode == 1


def test_mcp_tools():
    pytest.importorskip("mcp.server.mcpserver")
    from emepy.agent import mcp_server

    server = mcp_server(seconds=120)
    tools = {t.name for t in asyncio.run(server.list_tools())}
    assert tools == {"examples", "list_blocks", "list_kinds", "check_recipe", "run_recipe"}
    example = EXAMPLES["custom_solver"]
    reply = asyncio.run(server.call_tool("run_recipe", dict(recipe=example["recipe"], inputs=example["inputs"])))
    payload = reply.structured_content
    payload = payload.get("result", payload)
    assert payload["ok"] and .98 < payload["answer"]["outputs"]["T"] < 1.002


def test_the_approximate_method_is_never_verified():
    """These 100 thin slices once gave 99.99% with verified true. The answer is near 96%."""
    example = json.loads(json.dumps(EXAMPLES["taper"]))
    nodes = example["recipe"]["nodes"]
    nodes[2]["attrs"]["slices"] = 100
    nodes[3]["attrs"] = dict(method="fd_modes", tolerance=.01)
    answer = ask("run", recipe=example["recipe"], inputs=dict(wl=1.55, narrow=.5, wide=1., length=.5))
    assert answer["verified"] is False and answer["checks"][0]["ok"] is False
    assert any("uncertain" in w for w in answer["warnings"])
    nodes[3]["attrs"]["tolerance"] = .5
    answer = ask("run", recipe=example["recipe"], inputs=dict(wl=1.55, narrow=.5, wide=1., length=.5))
    assert answer["verified"] is False and answer["checks"][0]["ok"] is None


def test_pinned_recipes_and_named_ports():
    recipe = json.loads(json.dumps(EXAMPLES["custom_solver"]["recipe"]))
    recipe["nodes"][5]["op"] = "star"
    recipe["outputs"] = ["open", "half"]
    assert any("cascade" in w for w in ask("check", recipe=recipe)["warnings"])
    pinned = ask("pin", recipe=recipe)
    assert pinned["nodes"][5]["op"] == "cascade" and pinned["nodes"][0]["attrs"]["height"] == .22
    inputs = EXAMPLES["custom_solver"]["inputs"]
    old, new = (ask("run", recipe=r, inputs=inputs)["outputs"] for r in (recipe, pinned))
    assert old == new and new["open"]["ports"][0] == "left@0"
    assert len(new["half"]["s"]) == new["half"]["left"] + new["half"]["right"]


def test_every_output_needs_its_own_evidence():
    """One good solve must not vouch for the outputs beside it."""
    def node(name, op, refs, **attrs):
        return dict(name=name, op=op, refs=refs, attrs=attrs)

    index = dict(core=3.48, clad=1.44)
    coarse = dict(order=[2, 2], **index)
    body = dict(schema=1, inputs=[["a", "width"], ["L", "length"]], outputs=["d"], nodes=[
        node("d", "linear_strip_taper", ["a", "a", "L"], slices=1, **index)])
    nodes = [
        node("section", "strip", ["a"], **index), node("guide", "segment", ["section", "L"]),
        node("good", "solve", ["guide"], excitation="te0", tolerance=.02), node("T", "power", ["good"]),
        node("ma", "strip_modes", ["a"], **coarse), node("mb", "strip_modes", ["b"], **coarse),
        node("bad", "interface", ["ma", "mb"]),
        node("link", "result_network", ["good"]), node("two", "cascade", ["link", "link"]),
        node("slope", "power_gradient", ["a", "L"], body={"$graph": body}, wrt=["L"], density=2.),
    ]
    inputs = [["a", "width"], ["b", "width"], ["L", "length"]]
    answers = {}
    for outputs in (["T", "guide"], ["T", "bad"], ["T", "two"], ["slope"]):
        recipe = dict(schema=1, inputs=inputs, nodes=nodes, outputs=outputs)
        answers[outputs[-1]] = ask("run", recipe=recipe, inputs=dict(a=.5, b=.9, L=.3))
    assert answers["guide"]["verified"] and answers["guide"]["unconfirmed"] == []
    for name in ("bad", "two", "slope"):
        assert not answers[name]["verified"] and answers[name]["unconfirmed"] == [name]


def test_sweep_example_shows_nested_recipes():
    example = ask("examples")["sweep"]
    answer = ask("run", recipe=example["recipe"], inputs=example["inputs"])
    assert len(answer["outputs"]["curve"]["T"]) == 2 and answer["verified"]
    assert "$graph" in ask("blocks", produces="series")["sweep"]["options"]["body"]["help"]


def test_modules_cannot_print_into_the_answers(tmp_path):
    (tmp_path / "noisy.py").write_text("print('hello')\ndef setup():\n    print('again')\n")
    import os
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), *filter(None, sys.path)])}
    done = subprocess.run([sys.executable, "-m", "emepy", "--load", "noisy", '{"op": "help"}'], text=True,
                          capture_output=True, env=env)
    assert json.loads(done.stdout)["ok"] and "again" in done.stderr
