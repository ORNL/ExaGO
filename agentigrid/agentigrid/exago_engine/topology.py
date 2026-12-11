"""Deterministic graph-topology layer for power-grid networks.

Substations (buses joined by transformers) and the substation tiers around a
start bus, used by the contingency neighbor search; plus the branches incident
to a bus.

Pure module — no imports from agent_loop (avoids circular dependency).
All bus identifiers are external bus numbers (Bus.bus_i == Branch.fbus/tbus).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

from agentigrid.exago_parsers.matpower_model import Branch, MATNetwork


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_bus_set(net: MATNetwork) -> set[int]:
    return {b.bus_i for b in net.buses}


# ---------------------------------------------------------------------------
# Graph functions
# ---------------------------------------------------------------------------

def is_transformer(br: Branch) -> bool:
    """True for a transformer branch (MATPOWER TAP column != 0), False for a line.

    MATPOWER convention: ``ratio == 0`` marks a line; any other value (including
    1.0) marks a transformer. Phase shift and base-kV differences are not used.
    """
    return br.ratio != 0


def substation_map(
    net: MATNetwork, include_out_of_service: bool = False,
) -> dict[int, int]:
    """Group buses into substations: buses joined by transformers share one substation.

    Returns ``{bus_i: substation_id}`` for every bus, where the substation id is
    the smallest bus number in the group. A case with no transformers maps each
    bus to itself. Branches with status == 0 are ignored unless
    include_out_of_service=True.
    """
    parent: dict[int, int] = {b.bus_i: b.bus_i for b in net.buses}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for br in net.branches:
        if not include_out_of_service and br.status == 0:
            continue
        if not is_transformer(br) or br.fbus == br.tbus:
            continue
        if br.fbus not in parent or br.tbus not in parent:
            continue
        ra, rb = find(br.fbus), find(br.tbus)
        if ra != rb:
            # Keep the smaller bus number as the root → stable substation ids.
            lo, hi = min(ra, rb), max(ra, rb)
            parent[hi] = lo

    return {bus: find(bus) for bus in parent}


@dataclass
class SubstationScope:
    """Substations within a given number of line hops of the start substation(s).

    ``tiers[0]`` holds the start substation(s); ``tiers[d]`` the substations first
    reached across ``d`` lines (transformers add no hop). Substation ids are the
    smallest bus number in each substation.
    """

    start_buses: tuple[int, ...]
    depth: int
    tiers: list[list[int]]
    substation_of: dict[int, int]   # bus -> substation id, buses in scope only
    tier_of: dict[int, int]         # bus -> tier, buses in scope only

    @property
    def buses(self) -> list[int]:
        return sorted(self.substation_of)


def substations_within(
    net: MATNetwork,
    start_buses: list[int] | tuple[int, ...],
    depth: int,
    include_out_of_service: bool = False,
) -> SubstationScope:
    """All substations within ``depth`` line hops of the substation(s) of ``start_buses``.

    Buses joined by a transformer belong to the same substation (0 hops); each
    line between two substations is 1 hop. For a changed branch pass both end
    buses, so the tiers grow outward on both sides. There is no cap on the number
    of substations found.

    Raises ValueError for an unknown bus, an empty start list, or depth < 0.
    """
    if not start_buses:
        raise ValueError("start_buses must contain at least one bus.")
    if depth < 0:
        raise ValueError(f"depth must be >= 0, got {depth}.")
    bus_set = _build_bus_set(net)
    for b in start_buses:
        if b not in bus_set:
            raise ValueError(f"Bus {b} is not in the network.")

    sub_of = substation_map(net, include_out_of_service)

    # Substation graph: one edge per pair of substations joined by at least one line.
    sub_adj: dict[int, set[int]] = {s: set() for s in set(sub_of.values())}
    for br in net.branches:
        if not include_out_of_service and br.status == 0:
            continue
        if is_transformer(br) or br.fbus == br.tbus:
            continue
        if br.fbus not in sub_of or br.tbus not in sub_of:
            continue
        sa, sb = sub_of[br.fbus], sub_of[br.tbus]
        if sa != sb:
            sub_adj[sa].add(sb)
            sub_adj[sb].add(sa)

    tier0 = sorted({sub_of[b] for b in start_buses})
    tiers: list[list[int]] = [tier0]
    seen: set[int] = set(tier0)
    for _ in range(depth):
        nxt = sorted({nb for s in tiers[-1] for nb in sub_adj[s]} - seen)
        if not nxt:
            break
        tiers.append(nxt)
        seen.update(nxt)

    tier_of_sub = {s: d for d, tier in enumerate(tiers) for s in tier}
    substation_of = {bus: s for bus, s in sub_of.items() if s in tier_of_sub}
    tier_of = {bus: tier_of_sub[s] for bus, s in substation_of.items()}

    return SubstationScope(
        start_buses=tuple(start_buses),
        depth=depth,
        tiers=tiers,
        substation_of=substation_of,
        tier_of=tier_of,
    )


def incident_branches(
    net: MATNetwork,
    bus: int,
    include_out_of_service: bool = False,
) -> list[Branch]:
    """All Branch objects with fbus == bus or tbus == bus, in stable file order.

    Parallel circuits are returned as separate entries.
    Raises ValueError if bus is not in the network.
    """
    bus_set = _build_bus_set(net)
    if bus not in bus_set:
        raise ValueError(f"Bus {bus} is not in the network.")
    result = []
    for br in net.branches:
        if not include_out_of_service and br.status == 0:
            continue
        if br.fbus == bus or br.tbus == bus:
            result.append(br)
    return result


def nearest_buses(
    net: MATNetwork,
    start_buses: list[int] | tuple[int, ...],
    k: int,
    include_out_of_service: bool = False,
) -> dict[int, int]:
    """The ``k`` buses nearest to ``start_buses`` by hop count.

    Every line and every transformer is one hop; parallel circuits count once.
    Isolated buses (type 4) are never neighbours. The start buses are not included. If several buses tie at the distance of
    the k-th bus, all of them are kept, so more than ``k`` buses can be
    returned. Returns ``{bus: hops}`` ordered by distance, then bus number.

    Raises ValueError for an unknown bus, an empty start list, or k < 1.
    """
    if not start_buses:
        raise ValueError("start_buses must contain at least one bus.")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")
    bus_set = _build_bus_set(net)
    for b in start_buses:
        if b not in bus_set:
            raise ValueError(f"Bus {b} is not in the network.")

    # isolated buses (type 4) are left out, as ExaGO leaves them out
    adj: dict[int, set[int]] = {
        b.bus_i: set() for b in net.buses
        if b.type != ISOLATED_BUS or b.bus_i in start_buses
    }
    for br in net.branches:
        if not include_out_of_service and br.status == 0:
            continue
        if br.fbus == br.tbus or br.fbus not in adj or br.tbus not in adj:
            continue
        adj[br.fbus].add(br.tbus)
        adj[br.tbus].add(br.fbus)

    dist = {b: 0 for b in start_buses}
    frontier = sorted(set(start_buses))
    ranked: list[tuple[int, int]] = []
    while frontier and len(ranked) < k:
        nxt = sorted({nb for b in frontier for nb in adj[b]} - set(dist))
        for b in nxt:
            dist[b] = dist[frontier[0]] + 1
            ranked.append((dist[b], b))
        frontier = nxt
    return {b: d for d, b in ranked}


# ---------------------------------------------------------------------------
# Pure view formatters (token-bounded, LLM-facing)
# ---------------------------------------------------------------------------

def format_incident_branches_view(bus: int, branches: list[Branch]) -> str:
    """Compact, token-bounded text view of incident branches for the LLM."""
    header = f"Topology: branches incident to bus {bus} (in-service circuits).\n"
    if not branches:
        return header + f"[No in-service branches incident to bus {bus}.]\n"

    fb_w = max(4, max(len(str(br.fbus)) for br in branches))
    tb_w = max(4, max(len(str(br.tbus)) for br in branches))
    ra_w = max(5, max(len(f"{br.rateA:.0f}") for br in branches))

    header_row = f"{'fbus':>{fb_w}} | {'tbus':>{tb_w}} | {'rateA':>{ra_w}}"
    rows = [header_row]
    for br in branches:
        rows.append(f"{br.fbus:>{fb_w}} | {br.tbus:>{tb_w}} | {br.rateA:>{ra_w}.0f}")

    n = len(branches)
    note = (
        f"[{n} incident circuit(s). Parallel circuits are listed separately — each is an\n"
        f" independent branch-outage contingency.]"
    )
    return header + "\n".join(rows) + "\n" + note


# ---------------------------------------------------------------------------
# Islands after an outage
# ---------------------------------------------------------------------------

PQ_BUS = 1
REF_BUS = 3
ISOLATED_BUS = 4


def _detached_kind(load_mw: float, has_generation: bool) -> str:
    if has_generation and load_mw > 0:
        return "uncontrolled islanding"
    if load_mw > 0:
        return "load lost"
    if has_generation:
        return "generation lost"
    return "no load or generation"


@dataclass
class DetachedPart:
    """A part of the network cut off from the main island."""

    buses: list[int]
    load_mw: float
    has_generation: bool

    @property
    def kind(self) -> str:
        return _detached_kind(self.load_mw, self.has_generation)

    def describe(self, max_buses: int = 10) -> str:
        shown = ", ".join(str(b) for b in self.buses[:max_buses])
        more = f", ... ({len(self.buses)} buses)" if len(self.buses) > max_buses else ""
        return f"{self.kind}: buses [{shown}{more}], {self.load_mw:.1f} MW"


@dataclass
class OutageIslands:
    """Islands of a network after an outage.

    ``main`` is the island with a generator in service that can supply active
    power (Pmax > 0) and the most load (then the most buses). Every other island is in ``detached``. ``new_reference`` is set when the main
    island has no reference bus with a generator in service: it is the bus of
    the largest generator in service in the main island (by Pmax, then the
    lowest bus number).
    """

    main: list[int]
    detached: list[DetachedPart]
    new_reference: int | None = None

    @property
    def islanding(self) -> bool:
        """True if a detached part has both generation and load."""
        return any(p.kind == "uncontrolled islanding" for p in self.detached)


def _island_groups(net: MATNetwork) -> list[list[int]]:
    """Buses grouped by in-service branches, each group sorted, ordered by first bus.

    Isolated buses (type 4) are left out: ExaGO skips them and switches off
    the branches connected to them.
    """
    parent: dict[int, int] = {b.bus_i: b.bus_i for b in net.buses if b.type != ISOLATED_BUS}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for br in net.branches:
        if br.status == 0 or br.fbus not in parent or br.tbus not in parent:
            continue
        ra, rb = find(br.fbus), find(br.tbus)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    groups: dict[int, list[int]] = {}
    for bus in sorted(parent):
        groups.setdefault(find(bus), []).append(bus)
    return list(groups.values())


def islands_after_outage(net: MATNetwork) -> OutageIslands:
    """Split ``net`` into islands using in-service branches only.

    Pass the network with the outage already applied (status 0 on the
    outaged branches or generators).
    """
    groups = {bs[0]: bs for bs in _island_groups(net)}
    parent = {b for bs in groups.values() for b in bs}

    load = {b.bus_i: b.Pd for b in net.buses}
    in_service = [g for g in net.generators if g.status > 0 and g.bus in parent]
    gen_buses = {g.bus for g in in_service}
    # buses that can supply active power: a unit with Pmax <= 0 (a synchronous
    # condenser) cannot keep an island energised
    supply_buses = {g.bus for g in in_service if g.Pmax > 0}

    def island_load(buses: list[int]) -> float:
        return sum(load[b] for b in buses)

    # An island without generation cannot stay energised, so it is never the main
    # island while another island has a generator in service.
    powered = [bs for bs in groups.values() if any(b in supply_buses for b in bs)]
    main = max(powered or list(groups.values()), key=lambda bs: (island_load(bs), len(bs)))
    main_set = set(main)
    detached = [
        DetachedPart(
            buses=bs,
            load_mw=island_load(bs),
            has_generation=any(b in supply_buses for b in bs),
        )
        for bs in groups.values()
        if bs is not main
    ]

    ref_buses = {b.bus_i for b in net.buses if b.type == REF_BUS}
    new_reference = None
    if not (ref_buses & main_set & gen_buses):
        units = [g for g in in_service if g.bus in main_set]
        if units:
            new_reference = min(units, key=lambda g: (-g.Pmax, g.bus)).bus

    return OutageIslands(main=main, detached=detached, new_reference=new_reference)


def take_out_detached(net: MATNetwork, islands: OutageIslands) -> MATNetwork:
    """Copy of ``net`` in which only the main island is solved.

    Buses of the detached islands become isolated with no load, their
    generators go out of service, and ``islands.new_reference`` (if set)
    becomes the reference bus while the old one becomes a PQ bus. ``net``
    is not changed.
    """
    out = {b for part in islands.detached for b in part.buses}
    buses = []
    for bus in net.buses:
        if bus.bus_i in out:
            bus = replace(bus, type=ISOLATED_BUS, Pd=0.0, Qd=0.0)
        elif bus.bus_i == islands.new_reference:
            bus = replace(bus, type=REF_BUS)
        elif islands.new_reference is not None and bus.type == REF_BUS:
            # the old reference has no generator in service left
            bus = replace(bus, type=PQ_BUS)
        buses.append(bus)
    generators = [replace(g, status=0) if g.bus in out else g for g in net.generators]
    return replace(net, buses=buses, generators=generators)


# ---------------------------------------------------------------------------
# Radial branches
# ---------------------------------------------------------------------------

@dataclass
class RadialOutage:
    """A branch whose outage alone cuts a part off the network.

    The cut-off part is the side without generation, or else the side with
    less load (then fewer buses): the same rule ``islands_after_outage``
    uses. Generation means units in service with Pmax > 0; ``n_generators``
    counts them. ``buses`` lists it only when it is small.
    """

    fbus: int
    tbus: int
    n_buses: int
    load_mw: float
    n_generators: int
    buses: list[int]

    @property
    def kind(self) -> str:
        return _detached_kind(self.load_mw, self.n_generators > 0)


def radial_outages(net: MATNetwork, max_listed: int = 10) -> list[RadialOutage]:
    """Every in-service branch whose outage splits its island in two.

    These are the bridges of the bus graph, found in one depth-first pass,
    so the cost grows linearly with network size. A branch with a parallel
    circuit is never radial.
    """
    load = {b.bus_i: b.Pd for b in net.buses if b.type != ISOLATED_BUS}
    n_gen: dict[int, int] = {}
    for g in net.generators:
        if g.status > 0 and g.Pmax > 0 and g.bus in load:   # units that supply P
            n_gen[g.bus] = n_gen.get(g.bus, 0) + 1

    adj: dict[int, list[tuple[int, int]]] = {b: [] for b in load}
    edges = []
    for br in net.branches:
        if br.status == 0 or br.fbus == br.tbus:
            continue
        if br.fbus not in adj or br.tbus not in adj:
            continue
        eid = len(edges)
        edges.append(br)
        adj[br.fbus].append((br.tbus, eid))
        adj[br.tbus].append((br.fbus, eid))

    tin: dict[int, int] = {}
    low: dict[int, int] = {}
    order: list[int] = []
    out: list[RadialOutage] = []

    for root in sorted(adj):
        if root in tin:
            continue
        start = len(order)
        sub_load: dict[int, float] = {}
        sub_gen: dict[int, int] = {}
        end: dict[int, int] = {}
        bridges: list[tuple[int, int]] = []  # (bus below the bridge, edge id)

        def visit(v: int) -> None:
            tin[v] = low[v] = len(order)
            order.append(v)
            sub_load[v] = load[v]
            sub_gen[v] = n_gen.get(v, 0)

        visit(root)
        stack = [(root, -1, iter(adj[root]))]
        while stack:
            v, via, it = stack[-1]
            for w, eid in it:
                if eid == via:
                    continue
                if w in tin:
                    low[v] = min(low[v], tin[w])
                else:
                    visit(w)
                    stack.append((w, eid, iter(adj[w])))
                    break
            else:
                stack.pop()
                end[v] = len(order)
                if stack:
                    u = stack[-1][0]
                    low[u] = min(low[u], low[v])
                    sub_load[u] += sub_load[v]
                    sub_gen[u] += sub_gen[v]
                    if low[v] > tin[u]:
                        bridges.append((v, via))

        comp = order[start:]
        comp_load = sum(load[b] for b in comp)
        comp_gen = sum(n_gen.get(b, 0) for b in comp)
        for v, eid in bridges:
            # the buses below the bridge are order[tin[v]:end[v]]; lists are built
            # only when they are shown, so long radial feeders stay linear
            n_in = end[v] - tin[v]
            n_out = len(comp) - n_in
            load_out = comp_load - sub_load[v]
            gen_in, gen_out = sub_gen[v], comp_gen - sub_gen[v]
            if (gen_in > 0) != (gen_out > 0):
                cut_below = gen_in == 0
            else:
                cut_below = (sub_load[v], n_in) <= (load_out, n_out)
            if cut_below:
                n, mw, ng = n_in, sub_load[v], gen_in
                buses = order[tin[v]:end[v]] if n <= max_listed else []
            else:
                n, mw, ng = n_out, load_out, gen_out
                buses = (order[start:tin[v]] + order[end[v]:end[root]]
                         if n <= max_listed else [])
            br = edges[eid]
            out.append(RadialOutage(br.fbus, br.tbus, n, mw, ng, sorted(buses)))
    return out


_KIND_ORDER = ("uncontrolled islanding", "generation lost", "load lost", "no load or generation")


def format_radial_outages_view(outages: list[RadialOutage], max_rows: int = 40) -> str:
    """Compact text view of radial branches for the LLM, worst kind first."""
    header = "Topology: radial branches (an outage of one of them alone cuts part of the network off).\n"
    if not outages:
        return header + "[No radial branches: every in-service branch has an alternative path.]\n"

    counts = {k: 0 for k in _KIND_ORDER}
    for o in outages:
        counts[o.kind] += 1
    summary = ", ".join(f"{k}: {n}" for k, n in counts.items() if n)

    ranked = sorted(
        outages,
        key=lambda o: (_KIND_ORDER.index(o.kind), -o.load_mw, -o.n_buses, o.fbus, o.tbus),
    )
    rows = ["fbus | tbus | kind | buses cut off | load cut off (MW) | gens cut off"]
    for o in ranked[:max_rows]:
        listed = ",".join(str(b) for b in o.buses) if o.buses else f"{o.n_buses} buses"
        rows.append(
            f"{o.fbus} | {o.tbus} | {o.kind} | {listed} | {o.load_mw:.1f} | {o.n_generators}"
        )
    more = len(ranked) - max_rows
    if more > 0:
        rows.append(f"... {more} more not shown")

    note = (
        f"[{len(outages)} radial branch(es) — {summary}.\n"
        " Load lost and uncontrolled islanding follow from topology alone; no solve is needed\n"
        " to know the outcome. Generation lost leaves the main island solvable but may move\n"
        " the reference bus.]"
    )
    return header + "\n".join(rows) + "\n" + note


# ---------------------------------------------------------------------------
# Reference buses per island
# ---------------------------------------------------------------------------

@dataclass
class IslandReference:
    """Reference buses of one island and which of them have a generator in service."""

    buses: list[int]
    load_mw: float
    references: list[int]
    with_generation: list[int]

    @property
    def problem(self) -> str | None:
        if not self.references:
            return "no reference bus"
        if not self.with_generation:
            return "reference bus without a generator in service"
        if len(self.references) > 1:
            return "more than one reference bus (each one fixes an angle)"
        return None


def reference_check(net: MATNetwork) -> list[IslandReference]:
    """Reference buses (type 3) in every island of in-service branches.

    Isolated buses (type 4) are left out, as in ExaGO. Bus types are
    read, never changed.
    """
    types = {b.bus_i: b.type for b in net.buses}
    load = {b.bus_i: b.Pd for b in net.buses}
    gen_buses = {g.bus for g in net.generators if g.status > 0}
    out = []
    for buses in _island_groups(net):
        refs = [b for b in buses if types[b] == REF_BUS]
        out.append(IslandReference(
            buses=buses,
            load_mw=sum(load[b] for b in buses),
            references=refs,
            with_generation=[b for b in refs if b in gen_buses],
        ))
    return out


def format_reference_check_view(islands: list[IslandReference], max_rows: int = 20) -> str:
    """Compact text view of the reference check for the LLM."""
    header = "Topology: reference buses per island (in-service branches).\n"
    problems = [i for i in islands if i.problem]
    refs = sorted(b for i in islands for b in i.references)
    lines = [f"Islands: {len(islands)}. Reference buses: {refs if refs else 'none'}."]
    if not problems:
        lines.append("[Every island has exactly one reference bus with a generator in service.]")
        return header + "\n".join(lines) + "\n"

    lines.append("island buses | load (MW) | reference buses | problem")
    for i in sorted(problems, key=lambda i: -i.load_mw)[:max_rows]:
        listed = ",".join(map(str, i.buses)) if len(i.buses) <= 10 else f"{len(i.buses)} buses from {i.buses[0]}"
        lines.append(
            f"{listed} | {i.load_mw:.1f} | {i.references or 'none'} | {i.problem}"
        )
    more = len(problems) - max_rows
    if more > 0:
        lines.append(f"... {more} more not shown")
    lines.append(
        "[Bus types are not changed in the base model. A new reference is set only in a\n"
        " working copy, at the in-service generator with the largest Pmax in that island.]"
    )
    return header + "\n".join(lines) + "\n"
