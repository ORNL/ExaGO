"""Judge a run against the base case, violation by violation.

A run fails for a new violation (within limits in the base case), an
existing one made noticeably worse, or load that is served in the base case
and not in the run (buses left out of the run, or load shed by the solver).
Other existing violations are listed separately as already present in the
base case.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from agentigrid.exago_parsers.opflow_results import OPFLOWResult

WORSE_V_PU = 0.005       # existing voltage violation grown by more than this: worsened
WORSE_LOADING = 0.02     # existing overload grown by more than this (2 points of rate A)
VOLTAGE_TOL_PU = 0.001   # outside the band by no more than this: within the solver tolerance
LOADING_TOL = 0.001      # above rate A by no more than this (0.1 %): the same
MW_TOL = 0.01            # ExaGO prints MW with two decimals

V_FALLBACK = (0.9, 1.1)  # band for a bus without limits, as in the OPFLOW parser
_HAS_SOLUTION = ("feasible", "marginal")


@dataclass
class Violation:
    """One limit violation; ``excess`` is pu outside the band, or loading above 1."""

    kind: str            # "bus" or "branch"
    name: str
    value: float
    excess: float


@dataclass
class BaseComparison:
    verdict: str         # "passes", "fails", "not assessed" or "no solution"
    new: list[Violation] = field(default_factory=list)
    worsened: list[tuple[Violation, Violation]] = field(default_factory=list)
    existing: list[tuple[Violation, Violation]] = field(default_factory=list)
    not_served: list[tuple[int, float]] = field(default_factory=list)   # (bus, MW)
    notes: list[str] = field(default_factory=list)
    compared: bool = True


def _has_solution(result: OPFLOWResult | None) -> bool:
    if result is None:
        return False
    detail = result.feasibility_detail or ("feasible" if result.converged else "infeasible")
    return detail in _HAS_SOLUTION


def voltage_excess(
    bus_id: int, vm: float, bus_limits: dict[int, tuple[float, float]] | None = None,
) -> float:
    """pu outside the voltage band, or 0 within the band and its tolerance.

    A limit of 0 in the case means the default, as ExaGO reads it (0.9 / 1.1).
    """
    vmin, vmax = (bus_limits or {}).get(bus_id, V_FALLBACK)
    vmin, vmax = vmin or V_FALLBACK[0], vmax or V_FALLBACK[1]
    excess = max(vmin - vm, vm - vmax, 0.0)
    return excess if excess > VOLTAGE_TOL_PU else 0.0


def violations(
    result: OPFLOWResult, bus_limits: dict[int, tuple[float, float]] | None = None,
) -> dict[tuple[str, str], Violation]:
    """Bus voltages outside their band and branches above rate A, keyed by element.

    An excess within the solver tolerance (VOLTAGE_TOL_PU, LOADING_TOL) is not a
    violation. Parallel branches are told apart by their order between the same
    two buses.
    """
    out: dict[tuple[str, str], Violation] = {}
    for b in result.buses:
        excess = voltage_excess(b.bus_id, b.Vm, bus_limits)
        if excess > 0:
            name = str(b.bus_id)
            out[("bus", name)] = Violation("bus", name, b.Vm, excess)
    seen: dict[tuple[int, int], int] = {}
    for br in result.branches:
        pair = (min(br.from_bus, br.to_bus), max(br.from_bus, br.to_bus))
        seen[pair] = seen.get(pair, 0) + 1
        if br.status == 0 or br.Slim <= 0:
            continue
        loading = max(br.Sf, br.St) / br.Slim
        if loading > 1.0 + LOADING_TOL:
            name = f"{br.from_bus}-{br.to_bus}"
            if seen[pair] > 1:
                name += f" (circuit {seen[pair]})"
            out[("branch", name)] = Violation("branch", name, loading, loading - 1.0)
    return out


def load_not_served(base: OPFLOWResult, run: OPFLOWResult) -> list[tuple[int, float]]:
    """Load served in the base case and not in the run, by bus, largest first.

    A bus of the base case that is not in the run (ExaGO leaves out isolated
    buses) loses all its served load; a bus in both loses the growth of its
    shed load (Pdloss).
    """
    in_run = {b.bus_id: b for b in run.buses}
    out = []
    for b in base.buses:
        served = b.Pd - b.Pd_loss
        r = in_run.get(b.bus_id)
        lost = served if r is None else r.Pd_loss - b.Pd_loss
        if lost > MW_TOL:
            out.append((b.bus_id, lost))
    return sorted(out, key=lambda bl: (-bl[1], bl[0]))


def compare_with_base(
    base: OPFLOWResult | None,
    run: OPFLOWResult | None,
    bus_limits: dict[int, tuple[float, float]] | None = None,
) -> BaseComparison:
    """Compare ``run`` with ``base`` under the same limits."""
    if not _has_solution(base):
        return BaseComparison(
            "not assessed", compared=False,
            notes=["The base case has no solution, so the run cannot be judged against it."],
        )
    if not _has_solution(run):
        return BaseComparison(
            "no solution", compared=False,
            notes=["The run has no solution, so it does not pass; "
                   "analyze with query_type solver_verdict says why."],
        )

    in_base = violations(base, bus_limits)
    result = BaseComparison("passes")
    for key, v in violations(run, bus_limits).items():
        before = in_base.get(key)
        if before is None:
            result.new.append(v)
            continue
        limit = WORSE_V_PU if v.kind == "bus" else WORSE_LOADING
        if v.excess - before.excess > limit:
            result.worsened.append((before, v))
        else:
            result.existing.append((before, v))
    result.not_served = load_not_served(base, run)
    imbalance_before = {b.bus_id: abs(b.Pslack) + abs(b.Qslack) for b in base.buses}
    imbalance = [b.bus_id for b in run.buses
                 if abs(b.Pslack) + abs(b.Qslack) - imbalance_before.get(b.bus_id, 0.0) > MW_TOL]
    if imbalance:
        result.notes.append(f"Power imbalance (Pslack/Qslack) larger than in the base case at "
                            f"{len(imbalance)} bus(es): the run is not a balanced operating point.")
    if result.new or result.worsened or result.not_served or imbalance:
        result.verdict = "fails"
    for res, label in ((base, "base case"), (run, "run")):
        if res.feasibility_detail == "marginal":
            result.notes.append(f"The {label} did not fully converge (marginal).")
    return result


def _fmt(v: Violation) -> str:
    if v.kind == "bus":
        return f"{v.value:.4f} pu"
    return f"{v.value * 100:.1f}%"


def format_base_comparison_view(cmp: BaseComparison, label: str, max_rows: int = 10) -> str:
    """Compact text view for the LLM."""
    lines = [f"Base case comparison ({label}): {cmp.verdict.upper()}."]
    lines.extend(cmp.notes)
    if not cmp.compared:
        return "\n".join(lines) + "\n"

    def section(title: str, rows: list[str]) -> None:
        lines.append(f"{title}: {len(rows)}")
        lines.extend(f"  {r}" for r in rows[:max_rows])
        if len(rows) > max_rows:
            lines.append(f"  ... {len(rows) - max_rows} more")

    def worst(item) -> float:
        v = item[1] if isinstance(item, tuple) else item
        return -v.excess

    if cmp.not_served:
        total = sum(mw for _, mw in cmp.not_served)
        section(f"Load not served ({total:.1f} MW), buses", [
            f"bus {bus}: {mw:.1f} MW" for bus, mw in cmp.not_served
        ])
    section("New violations", [
        f"{v.kind} {v.name}: {_fmt(v)}" for v in sorted(cmp.new, key=worst)
    ])
    section("Existing violations made worse", [
        f"{a.kind} {a.name}: {_fmt(a)} -> {_fmt(b)}" for a, b in sorted(cmp.worsened, key=worst)
    ])
    section("Present in the base case, not made worse", [
        f"{a.kind} {a.name}: {_fmt(a)} -> {_fmt(b)}" for a, b in sorted(cmp.existing, key=worst)
    ])
    lines.append(
        f"[Worse means grown by more than {WORSE_V_PU} pu (voltage) or "
        f"{WORSE_LOADING * 100:.0f} points of rate A (branch).]"
    )
    return "\n".join(lines) + "\n"
