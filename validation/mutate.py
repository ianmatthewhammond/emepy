"""Prove the tests detect a missing return join, without editing the source."""
import pytest
import emepy.eme as engine


def missing_join(cell, join, periods):
    from emepy.network import star
    return star(cell.s_params[0], cell.s_params[0], cell.right_ports), 1


engine.repeat = missing_join
status = pytest.main(["-q", "tests/test_topology.py", "-k", "assembly", "--maxfail=1"])
if status != pytest.ExitCode.TESTS_FAILED:
    raise SystemExit("Mutation survived or pytest did not run")
print("Detected the deliberately omitted return join")
