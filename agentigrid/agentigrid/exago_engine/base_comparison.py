"""Judge a run against the base case, violation by violation.

A run fails only for a new violation (within limits in the base case) or an
existing one made noticeably worse. Other existing violations are listed
separately as already present in the base case.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from agentigrid.exago_parsers.opflow_results import OPFLOWResult

WORSE_V_PU = 0.005       # existing voltage violation grown by more than this: worsened
WORSE_LOADING = 0.02     # existing overload grown by more than this (2 points of rate A)

_V_FALLBACK = (0.9, 1.1)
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
    verdict: str         # "passes", "fails" or "not assessed"
    new: list[Violation] = field(default_factory=list)
    worsened: list[tuple[Violation, Violation]] = field(default_factory=list)
    existing: list[tuple[Violation, Violation]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    compared: bool = True


def _has_solution(result: OPFLOWResult | None) -> bool:
    if result is None:
        return False
    detail = result.feasibility_detail or ("feasible" if result.converged else "infeasible")
    return detail in _HAS_SOLUTION


def violations(
    result: OPFLOWResult, bus_limits: dict[int, tuple[float, float]] | None = None,
) -> dict[tuple[str, str], Violation]:
    """Bus voltages outside their band and branches above rate A, keyed by element.

    Parallel branches are told apart by their order between the same two buses.
    """
    out: dict[tuple[str, str], Violation] = {}
    for b in result.buses:
        vmin, vmax = (bus_limits or {}).get(b.bus_id, _V_FALLBACK)
        excess = max(vmin - b.Vm, b.Vm - vmax, 0.0)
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
        if loading > 1.0:
            name = f"{br.from_bus}-{br.to_bus}"
            if seen[pair] > 1:
                name += f" (circuit {seen[pair]})"
            out[("branch", name)] = Violation("branch", name, loading, loading - 1.0)
    return out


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
            "fails", compared=False,
            notes=["The run has no solution, so it does not pass."],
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
    if result.new or result.worsened:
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
