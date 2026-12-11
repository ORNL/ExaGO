"""The group of most affected buses, not only the single worst one.

A bus is in the group when its metric is at least ``SIMILAR`` times the worst
value. Metrics are computed for every bus, so the group is never cut short.
Values of one print step of Vm (0.001 pu) or less are not counted: ExaGO
prints Vm with three decimals, so such a value can be rounding alone.
"""

from __future__ import annotations

from dataclasses import dataclass

from agentigrid.exago_engine.base_comparison import VOLTAGE_TOL_PU, voltage_excess
from agentigrid.exago_parsers.opflow_results import OPFLOWResult

SIMILAR = 0.8

METRICS = {
    "voltage_change": "voltage change from the base case (pu)",
    "limit_distance": "distance outside the voltage band (pu)",
    "scenario_spread": "voltage range over wind scenarios (pu)",
}


@dataclass
class AffectedGroup:
    metric: str
    group: list[tuple[int, float]]   # (bus, value), worst first
    n_buses: int                     # buses with a value above VOLTAGE_TOL_PU
    areas: list[int]


def voltage_change(base: OPFLOWResult, run: OPFLOWResult) -> dict[int, float]:
    """|Vm(run) - Vm(base)| for every bus present in both results."""
    before = {b.bus_id: b.Vm for b in base.buses}
    return {b.bus_id: abs(b.Vm - before[b.bus_id]) for b in run.buses if b.bus_id in before}


def limit_distance(
    run: OPFLOWResult, bus_limits: dict[int, tuple[float, float]] | None = None,
) -> dict[int, float]:
    """pu outside the voltage band for every bus outside it (beyond the tolerance)."""
    out = {}
    for b in run.buses:
        excess = voltage_excess(b.bus_id, b.Vm, bus_limits)
        if excess > 0:
            out[b.bus_id] = excess
    return out


def affected_group(
    metric: str, values: dict[int, float], areas: dict[int, int] | None = None,
) -> AffectedGroup:
    """Buses whose value is at least ``SIMILAR`` of the worst, worst first."""
    nonzero = {b: v for b, v in values.items() if v > VOLTAGE_TOL_PU + 1e-9}
    if not nonzero:
        return AffectedGroup(metric, [], 0, [])
    worst = max(nonzero.values())
    group = sorted(
        ((b, v) for b, v in nonzero.items() if v >= SIMILAR * worst - 1e-12),
        key=lambda bv: (-bv[1], bv[0]),
    )
    in_areas = sorted({areas[b] for b, _ in group if b in areas}) if areas else []
    return AffectedGroup(metric, group, len(nonzero), in_areas)


def format_affected_group_view(result: AffectedGroup, label: str, max_rows: int = 30) -> str:
    """Compact text view for the LLM."""
    title = METRICS.get(result.metric, result.metric)
    lines = [f"Most affected buses ({label}), metric: {title}."]
    if not result.group:
        lines.append(f"[No bus is above {VOLTAGE_TOL_PU} pu by this metric.]")
        return "\n".join(lines) + "\n"

    worst = result.group[0][1]
    lines.append(
        f"Group: {len(result.group)} bus(es) at or above {SIMILAR:.0%} of the worst "
        f"({worst:.4f}), out of {result.n_buses} above {VOLTAGE_TOL_PU} pu."
    )
    lines.append("bus | value | share of worst")
    for bus, v in result.group[:max_rows]:
        lines.append(f"{bus} | {v:.4f} | {v / worst:.0%}")
    if len(result.group) > max_rows:
        lines.append(f"... {len(result.group) - max_rows} more in the group")
    if len(result.areas) == 1:
        lines.append(f"The whole group lies in area {result.areas[0]}.")
    elif result.areas:
        lines.append(f"Areas in the group: {result.areas}.")
    lines.append("[Report the whole group, ranked, and name the metric.]")
    return "\n".join(lines) + "\n"
