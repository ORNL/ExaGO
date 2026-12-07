"""Tests for reference_check and the reference_check topology query."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from agentigrid.exago_engine.agent_loop import AgentLoopController
from agentigrid.exago_engine.topology import format_reference_check_view, reference_check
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


def _gen(bus: int, status: int = 1) -> Generator:
    return Generator(
        bus=bus, Pg=0.0, Qg=0.0, Qmax=50.0, Qmin=-50.0, Vg=1.0,
        mBase=100.0, status=status, Pmax=100.0, Pmin=0.0,
    )


def _net(buses, branches, gens) -> MATNetwork:
    return MATNetwork(
        casename="test", version="2", baseMVA=100.0,
        buses=buses, generators=gens, branches=branches,
        gencost=[], header_comments="",
    )


@pytest.fixture
def two_areas():
    """Area 1-2-3 with reference 1; area 4-5 joined to it by 3-4; isolated bus 9."""
    buses = [_bus(1, btype=3), _bus(2, 30.0), _bus(3), _bus(4, btype=2), _bus(5, 20.0),
             _bus(9, btype=4)]
    branches = [_branch(1, 2), _branch(2, 3), _branch(3, 4), _branch(4, 5)]
    return _net(buses, branches, [_gen(1), _gen(4)])


def test_single_island_is_fine(two_areas):
    islands = reference_check(two_areas)
    assert len(islands) == 1
    assert islands[0].references == [1]
    assert islands[0].problem is None
    assert "exactly one reference bus" in format_reference_check_view(islands)


def test_island_without_reference(two_areas):
    two_areas.branches[2].status = 0
    islands = reference_check(two_areas)
    assert [i.buses for i in islands if i.problem] == [[4, 5]]
    assert islands[1].problem == "no reference bus"


def test_reference_without_generation(two_areas):
    two_areas.generators[0].status = 0
    islands = reference_check(two_areas)
    assert islands[0].problem == "reference bus without a generator in service"


def test_two_references_in_one_island(two_areas):
    two_areas.buses[3].type = 3
    islands = reference_check(two_areas)
    assert islands[0].references == [1, 4]
    assert islands[0].problem.startswith("more than one reference bus")


def test_bus_types_are_not_changed(two_areas):
    before = [b.type for b in two_areas.buses]
    two_areas.branches[2].status = 0
    reference_check(two_areas)
    assert [b.type for b in two_areas.buses] == before


def test_view_lists_problem_islands(two_areas):
    two_areas.branches[2].status = 0
    text = format_reference_check_view(reference_check(two_areas))
    assert "4,5 | 20.0 | none | no reference bus" in text
    assert "working copy" in text


@pytest.mark.skipif(not ACTIVSG200.exists(), reason="case_ACTIVSg200.m not available")
def test_activsg200_has_one_reference():
    islands = reference_check(parse_matpower(ACTIVSG200))
    assert [i.references for i in islands] == [[189]]
    assert islands[0].problem is None


@pytest.mark.skipif(not IEEE118.exists(), reason="ieee_118_bus_v10.m not available")
def test_reference_check_query(tmp_path):
    with patch("agentigrid.exago_engine.agent_loop.create_backend", return_value=MagicMock()), \
         patch("agentigrid.exago_engine.agent_loop.SimulationExecutor"):
        controller = AgentLoopController(_make_config(tmp_path))
    net = parse_matpower(IEEE118)
    controller._base_network = net
    controller._current_network = net
    kind, ok = controller._handle_topology_analyze(1, {}, "reference_check")
    assert (kind, ok) == ("analyze", True)
    assert controller._latest_results_text.startswith("Topology: reference buses per island")


def test_isolated_buses_are_left_out(two_areas):
    two_areas.buses[2].type = 4           # bus 3 isolated: area 4-5 no longer reached
    islands = reference_check(two_areas)
    assert [i.buses for i in islands] == [[1, 2], [4, 5]]
    assert islands[1].problem == "no reference bus"
