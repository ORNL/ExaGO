"""Tests for nearest_buses (hop count) in agentigrid.exago_engine.topology."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentigrid.exago_engine.topology import nearest_buses
from agentigrid.exago_parsers.matpower_model import Branch, Bus, MATNetwork
from agentigrid.exago_parsers.matpower_parser import parse_matpower

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "exago" / "examples"
IEEE118 = DATA_DIR / "ieee_118_bus_v10.m"


def _bus(bus_i: int) -> Bus:
    return Bus(
        bus_i=bus_i, type=1, Pd=0.0, Qd=0.0, Gs=0.0, Bs=0.0,
        area=1, Vm=1.0, Va=0.0, baseKV=138.0, zone=1, Vmax=1.1, Vmin=0.9,
    )


def _branch(fbus: int, tbus: int, status: int = 1, ratio: float = 0.0) -> Branch:
    return Branch(
        fbus=fbus, tbus=tbus, r=0.01, x=0.1, b=0.0,
        rateA=100.0, rateB=100.0, rateC=100.0,
        ratio=ratio, angle=0.0, status=status,
        angmin=-30.0, angmax=30.0,
    )


def _net(buses, branches) -> MATNetwork:
    return MATNetwork(
        casename="test", version="2", baseMVA=100.0,
        buses=[_bus(b) for b in buses], generators=[],
        branches=[_branch(*br) for br in branches],
        gencost=[], header_comments="",
    )


def test_chain_takes_k_buses():
    net = _net([1, 2, 3, 4, 5], [(1, 2), (2, 3), (3, 4), (4, 5)])
    assert nearest_buses(net, [1], 3) == {2: 1, 3: 2, 4: 3}


def test_ties_at_the_last_distance_are_kept():
    # Star: bus 1 has four neighbors one hop away.
    net = _net([1, 2, 3, 4, 5, 6], [(1, 2), (1, 3), (1, 4), (1, 5), (5, 6)])
    assert nearest_buses(net, [1], 3) == {2: 1, 3: 1, 4: 1, 5: 1}


def test_transformer_is_one_hop_and_parallel_circuits_count_once():
    net = _net([1, 2, 3], [(1, 2), (1, 2), (2, 3, 1, 1.05)])
    assert nearest_buses(net, [1], 2) == {2: 1, 3: 2}


def test_out_of_service_branch_is_skipped():
    net = _net([1, 2, 3], [(1, 2), (2, 3, 0)])
    assert nearest_buses(net, [1], 2) == {2: 1}
    assert nearest_buses(net, [1], 2, include_out_of_service=True) == {2: 1, 3: 2}


def test_start_bus_is_not_a_neighbor():
    net = _net([1, 2], [(1, 2)])
    assert 1 not in nearest_buses(net, [1], 5)


@pytest.mark.parametrize("start, k", [([], 1), ([9], 1), ([1], 0)])
def test_invalid_input(start, k):
    with pytest.raises(ValueError):
        nearest_buses(_net([1, 2], [(1, 2)]), start, k)


@pytest.mark.skipif(not IEEE118.exists(), reason="ieee_118_bus_v10.m not available")
def test_ieee118_bus_77():
    net = parse_matpower(IEEE118)
    assert nearest_buses(net, [77], 3) == {69: 1, 75: 1, 76: 1, 78: 1, 80: 1, 82: 1}


def test_isolated_bus_is_not_a_neighbour():
    # Bus 2 is isolated in the case (type 4): ExaGO leaves it and its branches out.
    net = _net([1, 2, 3, 4], [(1, 2), (1, 3), (3, 4)])
    net.buses[1].type = 4
    assert nearest_buses(net, [1], 2) == {3: 1, 4: 2}
