"""Tests for P and Q of a load from power factor, and the load_power query."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from agentigrid.exago_engine.agent_loop import AgentLoopController
from agentigrid.exago_engine.load_power import (
    format_load_power_view, load_power, system_power_factor,
)
from agentigrid.exago_parsers.matpower_model import Bus, MATNetwork


def _net(loads):
    buses = [Bus(i + 1, 1, p, q, 0, 0, 1, 1.0, 0.0, 138.0, 1, 1.1, 0.9)
             for i, (p, q) in enumerate(loads)]
    return MATNetwork("t", "2", 100.0, buses, [], [], [], "")


NET = _net([(50.0, 20.0), (30.0, 10.0)])   # 80 MW, 30 Mvar


def test_from_s_and_pf():
    lp = load_power(NET, s_mva=100.0, pf=0.9)
    assert (round(lp.p_mw, 1), round(lp.q_mvar, 1)) == (90.0, 43.6)


def test_leading_gives_negative_q():
    assert load_power(NET, p_mw=90.0, pf=0.9, leading=True).q_mvar == pytest.approx(-43.589, abs=1e-3)


def test_isolated_buses_are_left_out_of_the_system_power_factor():
    net = _net([(50.0, 20.0), (30.0, 10.0), (100.0, -100.0)])
    net.buses[2].type = 4
    assert system_power_factor(net) == pytest.approx(system_power_factor(NET))


def test_p_alone_uses_system_power_factor():
    pf = system_power_factor(NET)
    assert pf == pytest.approx(80 / (80 ** 2 + 30 ** 2) ** 0.5)
    lp = load_power(NET, p_mw=40.0)
    assert lp.q_mvar == pytest.approx(15.0)
    assert "assumption" in format_load_power_view(lp)


@pytest.mark.parametrize("kwargs", [
    {"s_mva": 10.0}, {"p_mw": 10.0, "pf": 1.2}, {},
    {"s_mva": 100.0, "p_mw": 10.0, "pf": 0.9},       # S and P together
    {"p_mw": -50.0, "pf": 0.9}, {"s_mva": 0.0, "pf": 0.9},
    {"p_mw": 10.0, "leading": True},                 # leading without pf
])
def test_bad_input(kwargs):
    with pytest.raises(ValueError):
        load_power(NET, **kwargs)


def _ctrl():
    ctrl = AgentLoopController.__new__(AgentLoopController)
    ctrl._config = MagicMock()
    ctrl._base_network = NET
    ctrl._current_network = NET
    ctrl._latest_results_text = None
    ctrl._error_feedback = None
    ctrl._journal = MagicMock()
    ctrl._print = lambda *a, **k: None
    return ctrl


def test_query():
    ctrl = AgentLoopController.__new__(AgentLoopController)
    ctrl._config = MagicMock()
    ctrl._base_network = NET
    ctrl._current_network = NET
    ctrl._latest_results_text = None
    ctrl._error_feedback = None
    ctrl._journal = MagicMock()
    ctrl._print = lambda *a, **k: None
    assert ctrl._handle_analyze(1, {"query_type": "load_power", "S": 100, "pf": 0.9}) == ("analyze", True)
    assert "P = 90.00 MW, Q = 43.59 Mvar" in ctrl._latest_results_text
    kind, _ = ctrl._handle_analyze(1, {"query_type": "load_power", "S": "x", "pf": 0.9})
    assert kind == "error"


@pytest.mark.parametrize("leading, sign", [(True, -1), ("true", -1), (False, 1), ("false", 1)])
def test_query_reads_leading(leading, sign):
    ctrl = _ctrl()
    ctrl._handle_analyze(1, {"query_type": "load_power", "S": 100, "pf": 0.9, "leading": leading})
    q = 43.59 * sign
    assert f"Q = {q:.2f} Mvar" in ctrl._latest_results_text


def test_query_rejects_unclear_leading():
    ctrl = _ctrl()
    kind, _ = ctrl._handle_analyze(1, {"query_type": "load_power", "S": 100, "pf": 0.9, "leading": "no"})
    assert kind == "error"
    assert "leading" in ctrl._error_feedback
