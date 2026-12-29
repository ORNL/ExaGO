"""Tests for islands_after_outage in agentigrid.exago_engine.topology."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentigrid.exago_engine.topology import islands_after_outage
from agentigrid.exago_parsers.matpower_model import Branch, Bus, Generator, MATNetwork
from agentigrid.exago_parsers.matpower_parser import parse_matpower

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "exago" / "examples"
ACTIVSG200 = DATA_DIR / "case_ACTIVSg200.m"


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


def _gen(bus: int, pmax: float, status: int = 1) -> Generator:
    return Generator(
        bus=bus, Pg=0.0, Qg=0.0, Qmax=50.0, Qmin=-50.0, Vg=1.0,
        mBase=100.0, status=status, Pmax=pmax, Pmin=0.0,
    )


def _net(buses, branches, gens) -> MATNetwork:
    return MATNetwork(
        casename="test", version="2", baseMVA=100.0,
        buses=buses, generators=gens, branches=branches,
        gencost=[], header_comments="",
    )


@pytest.fixture
def ring():
    """Reference bus 1; loads at 3 and 5; generators at 1, 3 and 4.

    1 - 2 - 3 - 4 - 5, with 2 - 5 closing a loop.
    """
    buses = [_bus(1, btype=3), _bus(2), _bus(3, 40.0, 2), _bus(4, btype=2), _bus(5, 60.0)]
    branches = [_branch(1, 2), _branch(2, 3), _branch(3, 4), _branch(4, 5), _branch(2, 5)]
    gens = [_gen(1, 380.0), _gen(3, 150.0), _gen(4, 200.0)]
    return _net(buses, branches, gens)


def _out(net: MATNetwork, fbus: int, tbus: int) -> MATNetwork:
    for br in net.branches:
        if {br.fbus, br.tbus} == {fbus, tbus}:
            br.status = 0
    return net


def test_outage_inside_a_loop_creates_no_island(ring):
    result = islands_after_outage(_out(ring, 3, 4))
    assert result.detached == []
    assert result.new_reference is None
    assert not result.islanding


def test_radial_load_is_lost():
    net = _net(
        [_bus(1, 100.0, btype=3), _bus(2, 30.0)],
        [_branch(1, 2)],
        [_gen(1, 200.0)],
    )
    result = islands_after_outage(_out(net, 1, 2))
    assert result.main == [1]
    assert [(p.buses, p.load_mw, p.kind) for p in result.detached] == [([2], 30.0, "load lost")]
    assert not result.islanding


def test_generation_and_load_cut_off_is_islanding(ring):
    # Without 2-3 and 3-4, bus 3 keeps its generator and its load.
    result = islands_after_outage(_out(_out(ring, 2, 3), 3, 4))
    assert [p.kind for p in result.detached] == ["uncontrolled islanding"]
    assert result.islanding


def test_main_island_is_the_one_with_most_load(ring):
    # Cutting 1-2 leaves the reference bus alone; the loads stay together.
    result = islands_after_outage(_out(ring, 1, 2))
    assert result.main == [2, 3, 4, 5]
    assert [(p.buses, p.kind) for p in result.detached] == [([1], "generation lost")]


def test_new_reference_is_the_largest_unit_in_service(ring):
    result = islands_after_outage(_out(ring, 1, 2))
    assert result.new_reference == 4


def test_reference_without_generator_needs_a_new_one(ring):
    ring.generators[0].status = 0
    result = islands_after_outage(ring)
    assert result.detached == []
    assert result.new_reference == 4


def test_input_network_is_not_changed(ring):
    before = [(br.fbus, br.tbus, br.status) for br in ring.branches]
    islands_after_outage(_out(ring, 1, 2))
    after = [(br.fbus, br.tbus, br.status) for br in ring.branches]
    assert before[1:] == after[1:]
    assert [b.type for b in ring.buses] == [3, 1, 2, 2, 1]


@pytest.mark.skipif(not ACTIVSG200.exists(), reason="case_ACTIVSg200.m not found")
class TestACTIVSg200:

    @pytest.fixture
    def net(self):
        return parse_matpower(ACTIVSG200)

    def test_radial_line_15_16(self, net):
        result = islands_after_outage(_out(net, 15, 16))
        assert [(p.buses, p.kind) for p in result.detached] == [([16], "load lost")]
        assert result.detached[0].load_mw == pytest.approx(44.8, abs=0.1)

    def test_step_up_transformer_187_189(self, net):
        result = islands_after_outage(_out(net, 187, 189))
        assert [(p.buses, p.kind) for p in result.detached] == [([189], "generation lost")]
        assert result.new_reference == 135


def test_take_out_detached(ring):
    from agentigrid.exago_engine.topology import ISOLATED_BUS, take_out_detached

    _out(ring, 1, 2)
    islands = islands_after_outage(ring)
    solved = take_out_detached(ring, islands)
    assert [b.type for b in solved.buses] == [ISOLATED_BUS, 1, 2, 3, 1]
    assert solved.generators[0].status == 0
    assert [b.type for b in ring.buses] == [3, 1, 2, 2, 1]
    assert ring.generators[0].status == 1


def test_describe_detached_part():
    net = _net(
        [_bus(1, 100.0, btype=3), _bus(2, 30.0)],
        [_branch(1, 2, status=0)],
        [_gen(1, 200.0)],
    )
    part = islands_after_outage(net).detached[0]
    assert part.describe() == "load lost: buses [2], 30.0 MW"


def test_island_without_generation_is_never_main():
    # Generators on buses 1 and 3 with 20 MW of load; the outage of 3-4 cuts off
    # bus 4 with 30 MW. Bus 4 has more load but cannot stay energised.
    buses = [_bus(1, btype=3), _bus(2, 20.0), _bus(3, btype=2), _bus(4, 30.0)]
    branches = [_branch(1, 2), _branch(2, 3), _branch(3, 4, status=0)]
    result = islands_after_outage(_net(buses, branches, [_gen(1, 100.0), _gen(3, 100.0)]))
    assert result.main == [1, 2, 3]
    assert [(p.buses, p.kind) for p in result.detached] == [([4], "load lost")]
    assert result.new_reference is None


def test_island_with_only_a_synchronous_condenser_is_not_powered():
    # Bus 4 (30 MW) keeps only a synchronous condenser (Pmax 0): it cannot
    # supply its load, so it is cut off and the reference stays at bus 1.
    buses = [_bus(1, btype=3), _bus(2, 20.0), _bus(3), _bus(4, 30.0, btype=2)]
    branches = [_branch(1, 2), _branch(2, 3), _branch(3, 4, status=0)]
    result = islands_after_outage(_net(buses, branches, [_gen(1, 100.0), _gen(4, 0.0)]))
    assert result.main == [1, 2, 3]
    assert [(p.buses, p.kind) for p in result.detached] == [([4], "load lost")]
    assert result.new_reference is None

def test_bus_isolated_before_the_outage_is_not_cut_off(ring):
    # Bus 9 is isolated in the case (type 4): ExaGO skips it, and it is not
    # something the outage cut off.
    ring.buses.append(_bus(9, 5.0, btype=4))
    ring.branches.append(_branch(9, 5))
    result = islands_after_outage(_out(ring, 3, 4))
    assert result.detached == []
    assert 9 not in result.main


def test_old_reference_becomes_pq_in_the_working_copy(ring):
    # The generator at reference bus 1 is lost, bus 1 stays in the main island.
    from agentigrid.exago_engine.topology import (
        PQ_BUS, REF_BUS, reference_check, take_out_detached,
    )
    ring.generators[0].status = 0
    islands = islands_after_outage(ring)
    assert islands.new_reference == 4
    solved = take_out_detached(ring, islands)
    types = {b.bus_i: b.type for b in solved.buses}
    assert [b for b, t in types.items() if t == REF_BUS] == [4]
    assert types[1] == PQ_BUS
    assert [i.problem for i in reference_check(solved)] == [None]
