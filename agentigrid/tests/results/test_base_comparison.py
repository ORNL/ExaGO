"""Tests for the violation-by-violation base case comparison."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from agentigrid.exago_engine.agent_loop import AgentLoopController
from agentigrid.exago_engine.base_comparison import (
    compare_with_base,
    format_base_comparison_view,
    violations,
)
from agentigrid.exago_parsers.opflow_results import BranchResult, BusResult, OPFLOWResult

from tests.analyses.test_contingency import _make_config

LIMITS = {i: (0.95, 1.05) for i in range(1, 7)}


def _bus(bus_id: int, vm: float) -> BusResult:
    return BusResult(bus_id, 0.0, 0.0, 0.0, 0.0, vm, 0.0, 0.0, 0.0, 0.0, 0.0)


def _branch(f: int, t: int, loading: float, status: int = 1) -> BranchResult:
    return BranchResult(f, t, status, loading * 100.0, loading * 90.0, 100.0, 0.0, 0.0)


def _result(vm: dict[int, float], loadings, detail: str = "feasible") -> OPFLOWResult:
    return OPFLOWResult(
        converged=detail == "feasible", objective_value=1000.0,
        convergence_status="", solver="IPOPT", model="POWER_BALANCE",
        objective_type="MIN_GEN_COST", num_iterations=10, solve_time=0.1,
        buses=[_bus(b, v) for b, v in vm.items()],
        branches=[_branch(f, t, x) for f, t, x in loadings],
        feasibility_detail=detail,
    )


@pytest.fixture
def base():
    # bus 5 already low (0.94); branch 1-2 already at 105 %
    return _result({1: 1.0, 2: 1.0, 5: 0.94, 6: 1.0}, [(1, 2, 1.05), (2, 5, 0.7)])


def test_violations_are_keyed_by_element(base):
    found = violations(base, LIMITS)
    assert set(found) == {("bus", "5"), ("branch", "1-2")}
    assert found[("bus", "5")].excess == pytest.approx(0.01)
    assert found[("branch", "1-2")].excess == pytest.approx(0.05)


def test_parallel_circuits_are_told_apart():
    res = _result({1: 1.0}, [(1, 2, 0.5), (2, 1, 1.2)])
    assert set(violations(res, LIMITS)) == {("branch", "2-1 (circuit 2)")}


def test_out_of_service_branch_is_ignored():
    res = _result({1: 1.0}, [])
    res.branches = [_branch(1, 2, 1.5, status=0)]
    assert violations(res, LIMITS) == {}


def test_unchanged_existing_violations_pass(base):
    run = _result({1: 1.0, 2: 1.0, 5: 0.944, 6: 1.0}, [(1, 2, 1.06), (2, 5, 0.7)])
    cmp = compare_with_base(base, run, LIMITS)
    assert cmp.verdict == "passes"
    assert [a.name for a, _ in cmp.existing] == ["5", "1-2"]


def test_new_violation_fails(base):
    run = _result({1: 1.0, 2: 1.0, 5: 0.94, 6: 1.07}, [(1, 2, 1.05), (2, 5, 0.7)])
    cmp = compare_with_base(base, run, LIMITS)
    assert cmp.verdict == "fails"
    assert [v.name for v in cmp.new] == ["6"]


def test_worsened_voltage_fails(base):
    run = _result({1: 1.0, 2: 1.0, 5: 0.93, 6: 1.0}, [(1, 2, 1.05), (2, 5, 0.7)])
    cmp = compare_with_base(base, run, LIMITS)
    assert cmp.verdict == "fails"
    assert [b.name for _, b in cmp.worsened] == ["5"]


def test_worsened_overload_fails(base):
    run = _result({1: 1.0, 2: 1.0, 5: 0.94, 6: 1.0}, [(1, 2, 1.08), (2, 5, 0.7)])
    cmp = compare_with_base(base, run, LIMITS)
    assert [b.name for _, b in cmp.worsened] == ["1-2"]


def test_base_without_solution_is_not_assessed(base):
    bad = _result({1: 1.0}, [], detail="infeasible")
    cmp = compare_with_base(bad, base, LIMITS)
    assert cmp.verdict == "not assessed"
    assert compare_with_base(None, base, LIMITS).verdict == "not assessed"


def test_run_without_solution_fails(base):
    cmp = compare_with_base(base, _result({1: 1.0}, [], detail="infeasible"), LIMITS)
    assert cmp.verdict == "fails"
    assert not cmp.compared


def test_marginal_runs_are_noted(base):
    run = _result({1: 1.0, 2: 1.0, 5: 0.94, 6: 1.0}, [(1, 2, 1.05)], detail="marginal")
    cmp = compare_with_base(base, run, LIMITS)
    assert cmp.verdict == "passes"
    assert any("marginal" in n for n in cmp.notes)


def test_view(base):
    run = _result({1: 1.0, 2: 1.0, 5: 0.93, 6: 1.07}, [(1, 2, 1.06), (2, 5, 0.7)])
    text = format_base_comparison_view(compare_with_base(base, run, LIMITS), "latest run")
    assert text.startswith("Base case comparison (latest run): FAILS.")
    assert "bus 6: 1.0700 pu" in text
    assert "bus 5: 0.9400 pu -> 0.9300 pu" in text
    assert "branch 1-2: 105.0% -> 106.0%" in text


class TestHandler:

    def _controller(self, tmp_path, base, latest):
        with patch("agentigrid.exago_engine.agent_loop.create_backend", return_value=MagicMock()), \
             patch("agentigrid.exago_engine.agent_loop.SimulationExecutor"):
            controller = AgentLoopController(_make_config(tmp_path))
        controller._base_network = None
        controller._base_opflow_result = base
        controller._opflow_results_cache = {0: base, 3: latest}
        controller._latest_opflow = latest
        return controller

    def test_latest_run(self, tmp_path, base):
        # no network loaded: the fallback band 0.9-1.1 applies
        run = _result({1: 1.0, 2: 1.0, 5: 0.94, 6: 1.12}, [(1, 2, 1.05)])
        c = self._controller(tmp_path, base, run)
        assert c._handle_analyze(4, {"query_type": "base_comparison"}) == ("analyze", True)
        assert "FAILS" in c._latest_results_text

    def test_named_iteration(self, tmp_path, base):
        c = self._controller(tmp_path, base, base)
        c._handle_analyze(4, {"query_type": "base_comparison", "iteration": 3})
        assert "(iteration 3)" in c._latest_results_text

    def test_unknown_iteration(self, tmp_path, base):
        c = self._controller(tmp_path, base, base)
        kind, _ = c._handle_analyze(4, {"query_type": "base_comparison", "iteration": 9})
        assert kind == "error"
        assert "iteration 9" in c._error_feedback
