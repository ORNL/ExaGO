"""Tests for marginal costs and the marginal_cost analysis query."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from agentigrid.exago_engine.agent_loop import AgentLoopController
from agentigrid.exago_engine.marginal_cost import (
    case_rows,
    format_marginal_cost_view,
    marginal_cost,
    unit_costs,
)
from agentigrid.exago_parsers.matpower_model import GenCost, Generator

from tests.grid_files.test_gencost import _net, _result


def _poly(*coeffs):
    return GenCost(2, 0.0, 0.0, len(coeffs), list(coeffs))


@pytest.mark.parametrize("cost, pg, expected", [
    (_poly(0.01, 20.0, 500.0), 100.0, 2 * 0.01 * 100 + 20),        # quadratic
    (_poly(0.001, 0.0, 100.0, 0.0), 10.0, 3 * 0.001 * 100 + 100),  # cubic
    (_poly(30.0, 7.0), 50.0, 30.0),                                # linear
    (_poly(99.0), 50.0, 0.0),                                      # constant only
])
def test_polynomial_slope(cost, pg, expected):
    assert marginal_cost(cost, pg) == pytest.approx(expected)


def test_piecewise_linear_slope():
    cost = GenCost(1, 0.0, 0.0, 3, [0.0, 0.0, 50.0, 1000.0, 100.0, 3000.0])
    assert marginal_cost(cost, 20.0) == pytest.approx(20.0)
    assert marginal_cost(cost, 80.0) == pytest.approx(40.0)


def test_merit_order_and_limits():
    gens = [Generator(1, 100.0, 0, 50, -50, 1.0, 100.0, 1, 100.0, 10.0),
            Generator(2, 40.0, 0, 50, -50, 1.0, 100.0, 1, 100.0, 10.0),
            Generator(3, 0.0, 0, 50, -50, 1.0, 100.0, 0, 100.0, 10.0)]
    units = unit_costs(gens, [_poly(0.0, 15.0, 0.0), _poly(0.1, 10.0, 0.0), _poly(0.0, 1.0, 0.0)])
    assert [(u.bus, u.at_limit) for u in units] == [(1, "Pmax"), (2, "")]   # unit 3 offline
    assert units[1].marginal == pytest.approx(18.0)
    text = format_marginal_cost_view(units, "latest run")
    assert "2 | 40.0 | 10-100 | 18.00 | " in text
    assert "Units between their limits: 1, marginal cost 18.00 to 18.00." in text


def _controller(net, latest=None):
    ctrl = AgentLoopController.__new__(AgentLoopController)
    ctrl._config = MagicMock()
    ctrl._base_network = net
    ctrl._current_network = net
    ctrl._latest_opflow = latest
    ctrl._latest_results_text = None
    ctrl._error_feedback = None
    ctrl._journal = MagicMock()
    ctrl._print = lambda *a, **k: None
    return ctrl


def test_query_uses_latest_run():
    ctrl = _controller(_net([[0.01, 20.0, 0.0], [0.0, 30.0, 0.0]]), _result([100.0, 40.0]))
    assert ctrl._handle_analyze(1, {"query_type": "marginal_cost"}) == ("analyze", True)
    text = ctrl._latest_results_text
    assert "(latest run)" in text
    assert text.index("\n1 | 100.0") > text.index("Pmin-Pmax")   # 22.00 before 30.00
    assert text.index("\n1 | 100.0") < text.index("\n2 | 40.0")


def test_query_without_a_run_uses_the_case_file():
    ctrl = _controller(_net([[0.0, 20.0, 0.0]]))
    ctrl._handle_analyze(1, {"query_type": "marginal_cost"})
    assert "(case file dispatch)" in ctrl._latest_results_text


def _gen(bus, pg=50.0, status=1):
    return Generator(bus, pg, 0, 50, -50, 1.0, 100.0, status, 100.0, 0.0)


def test_case_rows_follow_exago_output_order():
    # case rows: bus 3, bus 1, bus 5 (isolated, not printed), bus 3
    case = [_gen(3), _gen(1), _gen(5), _gen(3)]
    printed = [_gen(1), _gen(3), _gen(3)]          # ExaGO: bus by bus, isolated left out
    assert case_rows(printed, case) == [1, 0, 3]


def test_units_get_their_own_cost_when_the_output_is_reordered():
    case = [_gen(3), _gen(1)]
    costs = [_poly(0.0, 30.0, 0.0), _poly(0.0, 10.0, 0.0)]
    printed = [_gen(1, 60.0), _gen(3, 40.0)]
    units = unit_costs(printed, costs, case)
    assert [(u.bus, u.marginal) for u in units] == [(1, 10.0), (3, 30.0)]


def test_unit_at_a_limit_within_the_print_resolution():
    g = Generator(1, 57.12, 0, 50, -50, 1.0, 57.13, 1, 57.13, 10.0)   # Pmax 57.125 printed
    assert unit_costs([g], [_poly(0.0, 15.0, 0.0)])[0].at_limit == "Pmax"
