"""Tests for radial_outages and the radial_branches topology query."""

from __future__ import annotations

import copy
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from agentigrid.exago_engine.agent_loop import AgentLoopController
from agentigrid.exago_engine.topology import (
    format_radial_outages_view,
    islands_after_outage,
    radial_outages,
)
from agentigrid.exago_parsers.matpower_model import Branch, Bus, Generator, MATNetwork
from agentigrid.exago_parsers.matpower_parser import parse_matpower

from tests.analyses.test_contingency import _make_config

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "exago" / "examples"
ACTIVSG200 = DATA_DIR / "case_ACTIVSg200.m"
IEEE118 = DATA_DIR / "ieee_118_bus_v10.m"


def _bus(bus_i: int, pd: float = 0.0, btype: int = 1) -> Bus:
    return Bus(
        bus_i=bus_i, type=btype, Pd=pd, Qd=0.0, Gs=0.0, Bs=0.0,
        area=1, Vm=1.0, Va=0.0, baseKV=138.0, zone=1, Vmax=1.1, Vmin=0.9,
    )


def _branch(fbus: int, tbus: int, status: int = 1) -> Branch:
    return Branch(
        fbus=fbus, tbus=tbus, r=0.01, x=0.1, b=0.0,
        rateA=100.0, rateB=100.0, rateC=100.0,
        ratio=0.0, angle=0.0, status=status,
        angmin=-30.0, angmax=30.0,
    )


def _gen(bus: int, pmax: float = 100.0) -> Generator:
    return Generator(
        bus=bus, Pg=0.0, Qg=0.0, Qmax=50.0, Qmin=-50.0, Vg=1.0,
        mBase=100.0, status=1, Pmax=pmax, Pmin=0.0,
    )


@pytest.fixture
def feeder():
    """Loop 1-2-3 with a radial tail 3-4-5 and a generator spur 2-6.

    Bus 7 hangs on two parallel circuits from 1, so it is not radial.
    Load at 1, 4 and 5; generators at 1 and 6.
    """
    buses = [_bus(1, 100.0, 3), _bus(2), _bus(3), _bus(4, 10.0), _bus(5, 5.0),
             _bus(6, btype=2), _bus(7, 20.0)]
    branches = [_branch(1, 2), _branch(2, 3), _branch(3, 1), _branch(3, 4),
                _branch(4, 5), _branch(2, 6), _branch(1, 7), _branch(1, 7)]
    return MATNetwork(
        casename="test", version="2", baseMVA=100.0, buses=buses,
        generators=[_gen(1), _gen(6)], branches=branches,
        gencost=[], header_comments="",
    )


def _by_pair(outages):
    return {frozenset((o.fbus, o.tbus)): o for o in outages}


def _p(a, b):
    return frozenset((a, b))


def test_finds_tail_and_spur_only(feeder):
    found = _by_pair(radial_outages(feeder))
    assert set(found) == {_p(3, 4), _p(4, 5), _p(2, 6)}


def test_parallel_circuits_are_not_radial(feeder):
    assert _p(1, 7) not in _by_pair(radial_outages(feeder))


def test_cut_off_side_and_kind(feeder):
    found = _by_pair(radial_outages(feeder))
    assert found[_p(3, 4)].buses == [4, 5]
    assert found[_p(3, 4)].load_mw == pytest.approx(15.0)
    assert found[_p(3, 4)].kind == "load lost"
    assert found[_p(4, 5)].buses == [5]
    assert found[_p(2, 6)].buses == [6]
    assert found[_p(2, 6)].kind == "generation lost"


def test_out_of_service_branch_is_ignored(feeder):
    feeder.branches[2].status = 0          # opens the loop at 3-1
    found = _by_pair(radial_outages(feeder))
    assert _p(1, 2) in found and _p(2, 3) in found


def test_large_cut_off_part_is_not_listed(feeder):
    found = _by_pair(radial_outages(feeder, max_listed=1))
    assert found[_p(3, 4)].n_buses == 2
    assert found[_p(3, 4)].buses == []


def test_view_orders_worst_first(feeder):
    text = format_radial_outages_view(radial_outages(feeder))
    rows = text.splitlines()
    assert rows[2].startswith("2 | 6 | generation lost")
    assert "load lost: 2" in text
    assert "no solve is needed" in text


def test_view_without_radial_branches():
    net = MATNetwork(
        casename="test", version="2", baseMVA=100.0,
        buses=[_bus(1, 10.0, 3), _bus(2), _bus(3)],
        generators=[_gen(1)],
        branches=[_branch(1, 2), _branch(2, 3), _branch(3, 1)],
        gencost=[], header_comments="",
    )
    assert radial_outages(net) == []
    assert "No radial branches" in format_radial_outages_view([])


@pytest.mark.skipif(not ACTIVSG200.exists(), reason="case_ACTIVSg200.m not available")
class TestActivsg200:

    @pytest.fixture
    def net(self):
        return parse_matpower(ACTIVSG200)

    def test_known_cases(self, net):
        found = _by_pair(radial_outages(net))
        assert found[_p(15, 16)].kind == "load lost"
        assert found[_p(29, 30)].kind == "load lost"
        assert found[_p(187, 189)].kind == "generation lost"

    def test_matches_islands_after_outage(self, net):
        for o in radial_outages(net, max_listed=10_000):
            cut = copy.deepcopy(net)
            for br in cut.branches:
                if (br.fbus, br.tbus) == (o.fbus, o.tbus) and br.status:
                    br.status = 0
                    break
            islands = islands_after_outage(cut)
            assert len(islands.detached) == 1, (o.fbus, o.tbus)
            part = islands.detached[0]
            assert part.buses == o.buses
            assert part.kind == o.kind


@pytest.mark.skipif(not IEEE118.exists(), reason="ieee_118_bus_v10.m not available")
def test_radial_branches_query(tmp_path):
    with patch("agentigrid.exago_engine.agent_loop.create_backend", return_value=MagicMock()), \
         patch("agentigrid.exago_engine.agent_loop.SimulationExecutor"):
        controller = AgentLoopController(_make_config(tmp_path))
    net = parse_matpower(IEEE118)
    controller._base_network = net
    controller._current_network = net
    kind, ok = controller._handle_topology_analyze(1, {}, "radial_branches")
    assert (kind, ok) == ("analyze", True)
    assert controller._latest_results_text.startswith("Topology: radial branches")


def test_cut_off_side_has_no_generation():
    # The part beyond 3-4 has more load than the part with the generators,
    # but it is the part that is lost.
    net = MATNetwork(
        casename="test", version="2", baseMVA=100.0,
        buses=[_bus(1, 0.0, 3), _bus(2, 20.0), _bus(3), _bus(4, 30.0)],
        generators=[_gen(1), _gen(3)],
        branches=[_branch(1, 2), _branch(2, 3), _branch(3, 4)],
        gencost=[], header_comments="",
    )
    found = _by_pair(radial_outages(net))
    assert found[_p(3, 4)].buses == [4]
    assert found[_p(3, 4)].kind == "load lost"


def test_synchronous_condenser_is_not_generation():
    # Bus 4 has a synchronous condenser (Pmax 0): its side is still the lost one.
    net = MATNetwork(
        casename="test", version="2", baseMVA=100.0,
        buses=[_bus(1, 0.0, 3), _bus(2, 20.0), _bus(3), _bus(4, 30.0, 2)],
        generators=[_gen(1), _gen(3), _gen(4, 0.0)],
        branches=[_branch(1, 2), _branch(2, 3), _branch(3, 4)],
        gencost=[], header_comments="",
    )
    found = _by_pair(radial_outages(net))
    assert found[_p(3, 4)].buses == [4]
    assert found[_p(3, 4)].kind == "load lost"
    assert found[_p(3, 4)].n_generators == 0

def test_branch_to_isolated_bus_is_not_radial(feeder):
    feeder.buses.append(_bus(9, 5.0, 4))
    feeder.branches.append(_branch(5, 9))
    assert _p(5, 9) not in _by_pair(radial_outages(feeder))
