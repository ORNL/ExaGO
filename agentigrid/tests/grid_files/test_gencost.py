"""Polynomial cost curves with any number of coefficients (ncost)."""

from __future__ import annotations

import pytest

from agentigrid.exago_parsers.matpower_model import (
    Branch, Bus, GenCost, Generator, MATNetwork,
)
from agentigrid.exago_parsers.network_metadata import _gencost_tuple, network_metadata
from agentigrid.exago_parsers.opflow_results import GenResult, OPFLOWResult


def _net(costs: list[list[float]]) -> MATNetwork:
    buses = [Bus(i, 3 if i == 1 else 2, 10.0, 0.0, 0, 0, 1, 1.0, 0.0, 138.0, 1, 1.1, 0.9)
             for i in range(1, len(costs) + 1)]
    gens = [Generator(i, 50.0, 0.0, 50.0, -50.0, 1.0, 100.0, 1, 100.0, 0.0)
            for i in range(1, len(costs) + 1)]
    branches = [Branch(i, i + 1, 0.01, 0.1, 0.0, 100.0, 100.0, 100.0, 0.0, 0.0, 1, -30.0, 30.0)
                for i in range(1, len(costs))]
    gencost = [GenCost(2, 0.0, 0.0, len(c), list(c)) for c in costs]
    return MATNetwork("test", "2", 100.0, buses, gens, branches, gencost, "")


def test_tuple_keeps_every_coefficient():
    assert _gencost_tuple([0.01, 20.0, 5.0]) == (0.01, 20.0, 5.0)
    assert _gencost_tuple([0.001, 0.0, 100.0, 0.0]) == (0.001, 0.0, 100.0, 0.0)
    assert _gencost_tuple([0.0, 0.0, 100.0, 0.0]) == (0.0, 100.0, 0.0)   # zero c3 dropped


def test_tuple_pads_short_lists_at_the_high_end():
    assert _gencost_tuple([30.0, 0.0]) == (0.0, 30.0, 0.0)
    assert _gencost_tuple([]) == (0.0, 0.0, 0.0)


def test_metadata_reads_cubic_curves():
    # c0 is not lost (it was before), and a zero c3 is the same curve as ncost 3
    text = network_metadata(_net([[0.0, 0.0, 100.0, 0.0], [0.0, 100.0, 0.0]]))
    assert "identical quadratic cost coefficients (c2=0.0, c1=100.0, c0=0.0)" in text


def test_metadata_reads_linear_curves():
    text = network_metadata(_net([[30.0, 0.0], [30.0, 0.0]]))
    assert "c2=0.0, c1=30.0, c0=0.0" in text


def test_metadata_lists_marginal_curves_without_c0():
    costs = [[0.0, 0.0, 10.0 * k, float(k)] for k in range(1, 6)] + [[0.0, 0.0, 10.0, 99.0]]
    text = network_metadata(_net(costs))
    assert "6 distinct cost curves" in text
    assert "Distinct marginal-cost curves (c0 left out):" not in text  # 5 slopes > 4
    costs = [[0.0, 0.0, 10.0, float(k)] for k in range(6)]
    text = network_metadata(_net(costs))
    assert "c2=0.0, c1=10.0: 6 generator(s)" in text


def test_metadata_warns_where_exago_reads_costs_differently():
    text = network_metadata(_net([[0.001, 0.0, 10.0, 0.0], [0.0, 20.0, 0.0]]))
    assert "1 online generator(s) have a non-zero c3" in text
    assert "different ncost [3, 4]" in text
    text = network_metadata(_net([[0.0, 20.0, 0.0], [0.0, 30.0, 0.0]]))
    assert "ExaGO reads" not in text


def _result(pg: list[float]) -> OPFLOWResult:
    gens = [GenResult(i + 1, 1, "coal", p, 0.0, 0.0, 200.0, -50.0, 50.0) for i, p in enumerate(pg)]
    return OPFLOWResult(
        converged=True, objective_value=0.0, convergence_status="",
        solver="IPOPT", model="POWER_BALANCE", objective_type="MIN_GEN_COST",
        num_iterations=1, solve_time=0.1, generators=gens,
    )


@pytest.mark.parametrize("coeffs, expected", [
    ([0.01, 20.0, 5.0], 0.01 * 100 ** 2 + 20 * 100 + 5),
    ([0.001, 0.01, 20.0, 5.0], 0.001 * 100 ** 3 + 0.01 * 100 ** 2 + 20 * 100 + 5),
    ([30.0, 7.0], 30 * 100 + 7),
])
def test_generation_cost_any_ncost(coeffs, expected):
    cost = _result([100.0]).compute_generation_cost([GenCost(2, 0, 0, len(coeffs), coeffs)])
    assert cost == pytest.approx(expected)


def test_generator_listing_shows_each_units_own_cost():
    from unittest.mock import MagicMock

    from agentigrid.exago_engine.agent_loop import AgentLoopController

    net = _net([[0.0, 11.0, 0.0], [0.0, 22.0, 0.0]])
    ctrl = AgentLoopController.__new__(AgentLoopController)
    ctrl._config = MagicMock()
    ctrl._config.search.application = "opflow"
    ctrl._base_network = net
    ctrl._current_network = net
    ctrl._latest_opflow = _result([10.0, 90.0])   # listed by Pg: bus 2 first
    text = ctrl._run_analysis_query("generator cost")
    line = {int(l.split()[1].rstrip(":")): l for l in text.splitlines() if l.strip().startswith("Bus")}
    assert "cost_coeffs=[0.0, 11.0, 0.0]" in line[1]
    assert "cost_coeffs=[0.0, 22.0, 0.0]" in line[2]


def test_generator_listing_matches_costs_when_exago_reorders():
    from unittest.mock import MagicMock

    from agentigrid.exago_engine.agent_loop import AgentLoopController

    net = _net([[0.0, 11.0, 0.0], [0.0, 22.0, 0.0]])
    net.generators.reverse()            # case rows: bus 2 first, then bus 1
    net.gencost.reverse()
    ctrl = AgentLoopController.__new__(AgentLoopController)
    ctrl._config = MagicMock()
    ctrl._config.search.application = "opflow"
    ctrl._base_network = net
    ctrl._current_network = net
    ctrl._latest_opflow = _result([10.0, 90.0])   # ExaGO prints bus 1, then bus 2
    text = ctrl._run_analysis_query("generator cost")
    line = {int(l.split()[1].rstrip(":")): l for l in text.splitlines() if l.strip().startswith("Bus")}
    assert "cost_coeffs=[0.0, 11.0, 0.0]" in line[1]
    assert "cost_coeffs=[0.0, 22.0, 0.0]" in line[2]
