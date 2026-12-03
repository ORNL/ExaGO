"""Tests for the solver verdict (last exit message) and its analysis query."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from agentigrid.exago_engine.agent_loop import AgentLoopController
from agentigrid.exago_engine.solver_verdict import format_solver_verdict_view, solver_verdict
from agentigrid.exago_parsers.opflow_parser import parse_opflow_output

FIXTURE = Path(__file__).resolve().parent.parent / "fixtures" / "sample_opflow_output.txt"
OPTIMAL = "EXIT: Optimal Solution Found."


@pytest.fixture(scope="module")
def stdout():
    text = FIXTURE.read_text()
    assert OPTIMAL in text
    return text


def _exit(text: str, message: str) -> str:
    return text.replace(OPTIMAL, f"EXIT: {message}")


def test_optimal_run_keeps_feasibility_detail(stdout):
    r = parse_opflow_output(stdout)
    assert r.last_exit_status == "Optimal Solution Found."
    assert solver_verdict(r).verdict == r.feasibility_detail


def test_iteration_limit_is_not_found(stdout):
    r = parse_opflow_output(_exit(stdout, "Maximum Number of Iterations Exceeded."))
    v = solver_verdict(r)
    assert v.verdict == "not found"
    assert v.reason == f"feasible solution not found after {r.num_iterations} iterations"
    assert r.feasibility_detail == "marginal"     # unchanged field, unchanged rule


def test_local_infeasibility(stdout):
    r = parse_opflow_output(_exit(stdout, "Converged to a point of local infeasibility. Problem may be infeasible."))
    assert solver_verdict(r).verdict == "infeasible"


def test_other_stop_is_undetermined(stdout):
    r = parse_opflow_output(_exit(stdout, "Restoration Failed!"))
    assert solver_verdict(r).verdict == "undetermined"


def test_last_exit_message_counts(stdout):
    # a DCOPF start that stops early, then the ACOPF that solves
    two = _exit(stdout, "Maximum Number of Iterations Exceeded.") + "\n" + OPTIMAL + "\n"
    r = parse_opflow_output(two)
    assert r.ipopt_exit_status.startswith("Maximum Number")    # first message, as before
    assert r.last_exit_status == "Optimal Solution Found."
    assert solver_verdict(r).verdict == r.feasibility_detail


@pytest.mark.parametrize("marker", ["PETSC ERROR", "terminate called"])
def test_error_in_output_is_undetermined(stdout, marker):
    r = parse_opflow_output(stdout + f"\n[0]{marker}: something went wrong\n")
    assert r.solver_error == marker
    v = solver_verdict(r)
    assert v.verdict == "undetermined"
    assert "No answer about the network" in format_solver_verdict_view(v, "latest run")


def test_objective_zero(stdout):
    r = parse_opflow_output(stdout)
    r.objective_value = 0.0
    assert solver_verdict(r).verdict == "undetermined"
    assert solver_verdict(r, priced=False).verdict == r.feasibility_detail


def test_query(stdout):
    ctrl = AgentLoopController.__new__(AgentLoopController)
    ctrl._config = MagicMock()
    ctrl._base_network = None
    ctrl._current_network = None
    ctrl._latest_opflow = parse_opflow_output(_exit(stdout, "Maximum Number of Iterations Exceeded."))
    ctrl._opflow_results_cache = {}
    ctrl._latest_results_text = None
    ctrl._error_feedback = None
    ctrl._journal = MagicMock()
    ctrl._print = lambda *a, **k: None
    assert ctrl._handle_analyze(1, {"query_type": "solver_verdict"}) == ("analyze", True)
    assert ctrl._latest_results_text.startswith("Solver verdict (latest run): NOT FOUND.")
    kind, _ = ctrl._handle_analyze(1, {"query_type": "solver_verdict", "iteration": 4})
    assert kind == "error"
