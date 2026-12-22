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
