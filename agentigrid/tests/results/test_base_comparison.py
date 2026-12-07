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


def test_run_without_solution_is_not_a_project_failure(base):
    cmp = compare_with_base(base, _result({1: 1.0}, [], detail="infeasible"), LIMITS)
    assert cmp.verdict == "no solution"
    assert not cmp.compared
    assert any("solver_verdict" in n for n in cmp.notes)


def test_excess_within_tolerance_is_not_a_violation():
    res = _result({1: 1.0505, 2: 1.052, 3: 0.9492}, [(1, 2, 1.0005), (2, 3, 1.003)])
    assert set(violations(res, LIMITS)) == {("bus", "2"), ("branch", "2-3")}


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


def test_working_copy_limits_are_used(tmp_path, base):
    # The request narrowed the band to 0.97-1.03; bus 6 at 1.04 now violates it.
    from types import SimpleNamespace
    c = TestHandler()._controller(tmp_path, base, _result({1: 1.0, 2: 1.0, 5: 0.94, 6: 1.04}, [(1, 2, 1.05)]))
    c._current_network = SimpleNamespace(buses=[
        SimpleNamespace(bus_i=b, Vmin=0.97, Vmax=1.03) for b in (1, 2, 5, 6)
    ])
    c._handle_analyze(4, {"query_type": "base_comparison"})
    assert "bus 6: 1.0400 pu" in c._latest_results_text


def _with_load(res: OPFLOWResult, pd: dict[int, float], pd_loss=None, pslack=None):
    for b in res.buses:
        b.Pd = pd.get(b.bus_id, 0.0)
        b.Pd_loss = (pd_loss or {}).get(b.bus_id, 0.0)
        b.Pslack = (pslack or {}).get(b.bus_id, 0.0)
    return res


def test_load_of_a_bus_left_out_of_the_run_is_not_served(base):
    _with_load(base, {2: 40.0, 6: 25.0})
    run = _with_load(_result({1: 1.0, 2: 1.0, 5: 0.94}, [(1, 2, 1.05)]), {2: 40.0})
    cmp = compare_with_base(base, run, LIMITS)
    assert cmp.verdict == "fails"
    assert cmp.not_served == [(6, 25.0)]
    assert "Load not served (25.0 MW), buses: 1" in format_base_comparison_view(cmp, "run")


def test_load_shed_by_the_solver_is_not_served(base):
    _with_load(base, {2: 40.0}, pd_loss={2: 5.0})
    run = _with_load(_result({1: 1.0, 2: 1.0, 5: 0.94, 6: 1.0}, [(1, 2, 1.05)]),
                     {2: 40.0}, pd_loss={2: 12.0})
    cmp = compare_with_base(base, run, LIMITS)
    assert cmp.not_served == [(2, pytest.approx(7.0))]   # shed already in the base is not counted


def test_power_imbalance_fails_the_run(base):
    run = _with_load(_result({1: 1.0, 2: 1.0, 5: 0.94, 6: 1.0}, [(1, 2, 1.05)]), {}, pslack={6: 3.0})
    cmp = compare_with_base(base, run, LIMITS)
    assert cmp.verdict == "fails"
    assert any("Power imbalance" in n for n in cmp.notes)
    _with_load(base, {}, pslack={6: 3.0})          # the same imbalance in the base case
    assert compare_with_base(base, run, LIMITS).verdict == "passes"


def test_zero_limit_means_the_exago_default():
    # Vmin = 0 in the case: ExaGO reads it as 0.9
    found = violations(_result({1: 0.85, 2: 1.0}, []), {1: (0.0, 1.05), 2: (0.95, 0.0)})
    assert set(found) == {("bus", "1")}
    assert found[("bus", "1")].excess == pytest.approx(0.05)
