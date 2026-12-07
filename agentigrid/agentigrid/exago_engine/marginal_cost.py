"""Marginal cost of every generator in service at its present output.

Model 2 (polynomial, highest power first): the slope of the polynomial.
Model 1 (piecewise linear, (MW, $/h) points): the slope of the segment that
holds the output. The constant term never changes the dispatch.
"""

from __future__ import annotations

from dataclasses import dataclass

from agentigrid.exago_parsers.matpower_model import GenCost

# ExaGO prints Pg, Pmin and Pmax with two decimals, so a unit at a limit can
# differ from it by up to 0.01 MW in the output.
_AT_LIMIT_MW = 0.015


@dataclass
class UnitCost:
    bus: int
    pg: float
    pmin: float
    pmax: float
    marginal: float | None     # $/MWh, None when the cost row is unusable

    @property
    def at_limit(self) -> str:
        if self.pg >= self.pmax - _AT_LIMIT_MW:
            return "Pmax"
        if self.pg <= self.pmin + _AT_LIMIT_MW:
            return "Pmin"
        return ""


def marginal_cost(cost: GenCost, pg: float) -> float | None:
    """Slope of the cost curve at ``pg`` in $/MWh."""
    if cost.model == 2:
        coeffs = list(cost.coeffs)
        n = len(coeffs) - 1
        return sum(c * (n - i) * pg ** (n - i - 1) for i, c in enumerate(coeffs[:-1]))
    if cost.model == 1 and len(cost.coeffs) >= 4:
        pts = list(zip(cost.coeffs[0::2], cost.coeffs[1::2]))
        for (p0, c0), (p1, c1) in zip(pts, pts[1:]):
            if pg <= p1 or (p1, c1) == pts[-1]:
                return (c1 - c0) / (p1 - p0) if p1 != p0 else None
    return None


def case_rows(generators, case_generators) -> list[int | None]:
    """Row in the case generator table of every generator in ``generators``.

    ExaGO prints generators bus by bus (in the order of the bus table) and
    leaves out those at isolated buses, so the OPFLOW output does not follow
    the case order. At one bus the order is the case order, so the k-th
    generator printed at a bus is the k-th generator of the case at that bus.
    """
    rows_at_bus: dict[int, list[int]] = {}
    for i, g in enumerate(case_generators):
        rows_at_bus.setdefault(g.bus, []).append(i)
    taken: dict[int, int] = {}
    out: list[int | None] = []
    for g in generators:
        k = taken.get(g.bus, 0)
        taken[g.bus] = k + 1
        rows = rows_at_bus.get(g.bus, [])
        out.append(rows[k] if k < len(rows) else None)
    return out


def unit_costs(generators, gencost: list[GenCost], case_generators=None) -> list[UnitCost]:
    """Units in service, cheapest marginal cost first.

    Row i of ``gencost`` belongs to generator i of the case. Pass the case
    generators as ``case_generators`` when ``generators`` come from an OPFLOW
    output, so that each unit gets its own cost row.
    """
    rows = (case_rows(generators, case_generators) if case_generators is not None
            else list(range(len(generators))))
    out = []
    for g, i in zip(generators, rows):
        if g.status <= 0:
            continue
        m = marginal_cost(gencost[i], g.Pg) if i is not None and i < len(gencost) else None
        out.append(UnitCost(g.bus, g.Pg, g.Pmin, g.Pmax, m))
    return sorted(out, key=lambda u: (u.marginal is None, u.marginal or 0.0, u.bus))


def format_marginal_cost_view(units: list[UnitCost], label: str, max_rows: int = 30) -> str:
    """Compact text view for the LLM: merit order with the output of each unit."""
    lines = [f"Marginal cost of units in service ({label}), cheapest first, in $/MWh."]
    if not units:
        return "\n".join(lines + ["[No units in service.]"]) + "\n"
    lines.append("bus | Pg (MW) | Pmin-Pmax | marginal cost | at limit")
    for u in units[:max_rows]:
        m = "n/a" if u.marginal is None else f"{u.marginal:.2f}"
        lines.append(f"{u.bus} | {u.pg:.1f} | {u.pmin:.0f}-{u.pmax:.0f} | {m} | {u.at_limit}")
    if len(units) > max_rows:
        lines.append(f"... {len(units) - max_rows} more units")
    free = [u for u in units if u.marginal is not None and not u.at_limit]
    if free:
        lo, hi = min(u.marginal for u in free), max(u.marginal for u in free)
        lines.append(f"Units between their limits: {len(free)}, marginal cost {lo:.2f} to {hi:.2f}.")
    lines.append("[The constant term c0 never changes the dispatch. Units at a limit do not "
                 "set the marginal price.]")
    return "\n".join(lines) + "\n"
