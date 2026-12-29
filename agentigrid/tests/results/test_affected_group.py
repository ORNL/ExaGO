"""Tests for the most-affected-bus group and the affected_group query."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agentigrid.exago_engine.affected_group import (
    affected_group,
    format_affected_group_view,
    limit_distance,
    voltage_change,
)
from agentigrid.exago_parsers.opflow_results import BusResult, OPFLOWResult

from tests.results.test_scenario_voltage_spread import (
    _controller,
    _make_workdir,
    _push_sim_entry,
)


def _result(vm: dict[int, float]) -> OPFLOWResult:
    return OPFLOWResult(
        converged=True, objective_value=1.0, convergence_status="",
        solver="IPOPT", model="POWER_BALANCE", objective_type="MIN_GEN_COST",
        num_iterations=1, solve_time=0.1,
        buses=[BusResult(b, 0, 0, 0, 0, v, 0, 0, 0, 0, 0) for b, v in vm.items()],
        feasibility_detail="feasible",
    )


def test_group_keeps_every_bus_near_the_worst():
    g = affected_group("voltage_change", {1: 0.10, 2: 0.085, 3: 0.08, 4: 0.079, 5: 0.0})
    assert [b for b, _ in g.group] == [1, 2, 3]
    assert g.n_buses == 4


def test_ties_are_ranked_by_bus_number():
    g = affected_group("voltage_change", {7: 0.05, 3: 0.05})
    assert [b for b, _ in g.group] == [3, 7]


def test_no_affected_bus():
    g = affected_group("limit_distance", {1: 0.0})
    assert g.group == []
    assert "No bus is above 0.001 pu" in format_affected_group_view(g, "latest run")


def test_areas_of_the_group():
    values = {1: 0.10, 2: 0.09, 3: 0.01}
    assert affected_group("x", values, {1: 2, 2: 2, 3: 1}).areas == [2]
    assert affected_group("x", values, {1: 2, 2: 1, 3: 1}).areas == [1, 2]


def test_voltage_change_and_limit_distance():
    base = _result({1: 1.00, 2: 1.00, 3: 0.97})
    run = _result({1: 0.95, 2: 1.02, 3: 0.93})
    assert voltage_change(base, run) == pytest.approx({1: 0.05, 2: 0.02, 3: 0.04})
    limits = {1: (0.95, 1.05), 2: (0.95, 1.05), 3: (0.95, 1.05)}
    assert limit_distance(run, limits) == pytest.approx({3: 0.02})


def test_view():
    g = affected_group("voltage_change", {4: 0.05, 9: 0.045, 2: 0.01}, {4: 1, 9: 1, 2: 3})
    text = format_affected_group_view(g, "latest run")
    assert "metric: voltage change from the base case (pu)" in text
    assert "Group: 2 bus(es)" in text
    assert "9 | 0.0450 | 90%" in text
    assert "The whole group lies in area 1." in text


class TestHandler:

    def _with_runs(self, tmp_path, application="opflow"):
        c = _controller(tmp_path, application=application)
        c._base_network = SimpleNamespace(buses=[
            SimpleNamespace(bus_i=b, area=1, Vmin=0.95, Vmax=1.05) for b in (1, 2, 3)
        ])
        c._base_opflow_result = _result({1: 1.0, 2: 1.0, 3: 1.0})
        c._latest_opflow = _result({1: 0.96, 2: 0.99, 3: 0.92})
        return c

    def test_voltage_change(self, tmp_path):
        c = self._with_runs(tmp_path)
        kind, _ = c._handle_analyze(2, {"query_type": "affected_group", "metric": "voltage_change"})
        assert kind == "analyze"
        assert "Group: 1 bus(es)" in c._latest_results_text
        assert "3 | 0.0800" in c._latest_results_text

    def test_limit_distance(self, tmp_path):
        c = self._with_runs(tmp_path)
        c._handle_analyze(2, {"query_type": "affected_group", "metric": "limit_distance"})
        assert "3 | 0.0300 | 100%" in c._latest_results_text

    def test_scenario_spread(self, tmp_path):
        wd = _make_workdir(tmp_path, [{1: 1.0, 2: 0.95, 3: 1.0}, {1: 1.0, 2: 1.05, 3: 1.09}])
        c = _controller(tmp_path)
        _push_sim_entry(c, wd)
        kind, _ = c._handle_analyze(2, {"query_type": "affected_group", "metric": "scenario_spread"})
        assert kind == "analyze"
        assert "(2 scenarios)" in c._latest_results_text
        assert "Group: 2 bus(es)" in c._latest_results_text

    def test_scenario_spread_needs_sopflow(self, tmp_path):
        c = self._with_runs(tmp_path)
        kind, _ = c._handle_analyze(2, {"query_type": "affected_group", "metric": "scenario_spread"})
        assert kind == "error"

    def test_unknown_metric(self, tmp_path):
        c = self._with_runs(tmp_path)
        kind, _ = c._handle_analyze(2, {"query_type": "affected_group", "metric": "speed"})
        assert kind == "error"
        assert "voltage_change" in c._error_feedback


def test_limit_distance_tolerance():
    run = _result({1: 1.0505, 2: 1.06})
    limits = {1: (0.95, 1.05), 2: (0.95, 1.05)}
    assert limit_distance(run, limits) == pytest.approx({2: 0.01})


def test_changes_within_one_print_step_are_not_counted():
    # Vm is printed with three decimals: 0.001 pu can be rounding alone
    g = affected_group("voltage_change", {1: 0.0004, 2: 0.001, 3: 0.0009})
    assert g.group == [] and g.n_buses == 0
    g = affected_group("voltage_change", {1: 0.001, 2: 0.004, 3: 0.0035})
    assert g.group == [(2, 0.004), (3, 0.0035)] and g.n_buses == 2
