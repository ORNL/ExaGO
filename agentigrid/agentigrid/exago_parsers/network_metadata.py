"""Static network metadata for LLM context.

Computes structural facts about a MATPOWER network that are constant for
the duration of a search session: which buses are slack, which generators
are must-run (Pmin == Pmax) or offline, and the diversity of cost curves
across online generators. Surfacing these up-front prevents the LLM from
wasting iterations on commands that can have no effect (e.g. dispatching
the slack bus, redispatching among generators that share identical cost
curves).
"""

from __future__ import annotations

from agentigrid.exago_parsers.matpower_model import MATNetwork


_UNIFORM_COST_WARNING_TEMPLATE = (
    "WARNING: All {n} online generators share identical {kind} cost "
    "coefficients ({coeffs}). Under PFLOW with default "
    "dispatch, total generation cost is essentially fixed by the load "
    "level — redispatch among these generators cannot reduce cost. If the "
    "goal is cost minimization, consider reporting this finding rather "
    "than searching further."
)


def _gencost_tuple(coeffs: list[float]) -> tuple[float, ...]:
    """Return all coefficients of a polynomial cost entry, highest power first.

    MATPOWER lists ncost coefficients from the highest power down to c0, so a
    shorter list is padded with leading zeros to at least (c2, c1, c0); a
    cubic (ncost = 4) keeps a non-zero c3 term. A zero c3 is dropped, so the
    same curve gives the same tuple whatever its ncost.
    """
    values = [float(c) for c in coeffs]
    while len(values) > 3 and values[0] == 0.0:
        values.pop(0)
    return tuple([0.0] * (3 - len(values)) + values)


def _exago_cost_warnings(net: MATNetwork) -> list[str]:
    """How ExaGO's reader differs from the cost rows of the case.

    ExaGO reads only polynomial curves (model 2) up to quadratic: with
    ncost = 4 it skips c3, and it reads every row with the largest ncost of
    the file, so a shorter row is misread.
    """
    rows = [gc for g, gc in zip(net.generators, net.gencost) if g.status == 1]
    out = []
    n_cubic = sum(1 for gc in rows if gc.model == 2 and len(gc.coeffs) >= 4 and gc.coeffs[0] != 0)
    if n_cubic:
        out.append(f"WARNING: {n_cubic} online generator(s) have a non-zero c3. ExaGO reads "
                   "cost curves up to quadratic and drops c3, so its objective and "
                   "dispatch do not include it.")
    ncosts = sorted({gc.ncost for gc in net.gencost[:len(net.generators)] if gc.model == 2})
    if len(ncosts) > 1:
        out.append(f"WARNING: cost rows have different ncost {ncosts}. ExaGO reads every "
                   f"row as ncost {ncosts[-1]}, so the shorter rows are misread.")
    if any(gc.model != 2 for gc in rows):
        out.append("WARNING: some online generators have a piecewise linear cost (model 1). "
                   "ExaGO reads only polynomial costs (model 2) and reports an input error.")
    return out


def _format_coeffs(coeffs: tuple[float, ...]) -> str:
    """'c2=..., c1=..., c0=...' (with c3 and higher when present)."""
    n = len(coeffs)
    return ", ".join(f"c{n - 1 - i}={c}" for i, c in enumerate(coeffs))


def _format_bus_list(buses: list[int], max_inline: int = 12) -> str:
    """Format a bus list for the prompt: inline if short, summarised if long."""
    if not buses:
        return "(none)"
    if len(buses) <= max_inline:
        return ", ".join(str(b) for b in buses)
    head = ", ".join(str(b) for b in buses[:max_inline])
    return f"{head}, ... ({len(buses)} total)"


def network_metadata(net: MATNetwork) -> str:
    """Build the Network Metadata section for the LLM system prompt.

    Args:
        net: Parsed MATPOWER network.

    Returns:
        A multi-line string describing structural facts about the network.
        Aim for under ~25 lines for typical 200-bus networks.
    """
    lines: list[str] = []
    lines.append("=== Network Metadata (static facts, computed once) ===")
    lines.append("")

    # --- Slack / reference bus ---
    slack_buses = [b.bus_i for b in net.buses if b.type == 3]
    if slack_buses:
        lines.append(
            f"Slack/reference bus: {', '.join(str(b) for b in slack_buses)}"
        )
        lines.append(
            "  Note: set_gen_dispatch on the slack bus has no effect — the "
            "slack bus's Pg is determined by power balance."
        )
    else:
        lines.append("Slack/reference bus: (none defined; type=3 not found)")
    lines.append("")

    # --- Must-run generators (Pmin == Pmax) ---
    must_run = [
        g.bus for g in net.generators
        if g.status == 1 and g.Pmax == g.Pmin
    ]
    if must_run:
        lines.append(
            f"Must-run generators (Pmin == Pmax, dispatch fixed): "
            f"{_format_bus_list(must_run)}"
        )
        lines.append(
            "  Note: set_gen_dispatch to a different value on these "
            "generators will be a no-op."
        )
    else:
        lines.append("Must-run generators (Pmin == Pmax): (none)")

    # --- Offline generators ---
    offline = [
        (g.bus, g.Pmax) for g in net.generators if g.status == 0
    ]
    if offline:
        offline_strs = [f"{b}(Pmax={pm:g})" for b, pm in offline[:10]]
        suffix = f", ... ({len(offline)} total)" if len(offline) > 10 else ""
        lines.append(
            f"Offline generators (status=0): {', '.join(offline_strs)}{suffix}"
        )
        lines.append(
            "  Note: candidates for set_gen_status: 1 if more capacity is needed."
        )
    else:
        lines.append("Offline generators: (none)")
    lines.append("")

    # --- Cost coefficient diversity ---
    online_with_cost: list[tuple[int, tuple[float, ...]]] = []
    for i, g in enumerate(net.generators):
        if g.status != 1:
            continue
        if i >= len(net.gencost):
            continue
        gc = net.gencost[i]
        if gc.model != 2:
            continue
        coeffs = _gencost_tuple(gc.coeffs)
        # Skip generators with all-zero cost (placeholder rows for non-cost
        # generators like wind/PV that have no fuel cost).
        if all(c == 0.0 for c in coeffs):
            continue
        online_with_cost.append((g.bus, coeffs))

    unique_tuples: dict[tuple[float, ...], list[int]] = {}
    for bus, coeffs in online_with_cost:
        unique_tuples.setdefault(coeffs, []).append(bus)

    n_unique = len(unique_tuples)
    n_priced = len(online_with_cost)

    if n_priced == 0:
        lines.append("Generator cost curves: (no priced generators)")
    elif n_unique == 1:
        coeffs = next(iter(unique_tuples))
        kind = {3: "quadratic", 4: "cubic"}.get(len(coeffs), "polynomial")
        lines.append(
            _UNIFORM_COST_WARNING_TEMPLATE.format(
                n=n_priced, kind=kind, coeffs=_format_coeffs(coeffs),
            )
        )
    elif n_unique <= 4:
        lines.append(
            f"Generator cost curves: {n_unique} unique tuples across "
            f"{n_priced} priced online generators:"
        )
        for coeffs, buses in unique_tuples.items():
            lines.append(
                f"  {_format_coeffs(coeffs)}: "
                f"buses {_format_bus_list(buses)}"
            )
    else:
        lines.append(
            f"Generator cost curves: {n_unique} distinct cost curves across "
            f"{n_priced} priced online generators; see analyze action for "
            "full listing."
        )
        # Summarise marginal-cost diversity since c0 is just a constant.
        marginal: dict[tuple[float, ...], int] = {}
        for _, coeffs in online_with_cost:
            marginal[coeffs[:-1]] = marginal.get(coeffs[:-1], 0) + 1
        if len(marginal) <= 4:
            lines.append("  Distinct marginal-cost curves (c0 left out):")
            for slope, count in sorted(marginal.items()):
                lines.append(
                    f"    {_format_coeffs(slope + (0.0,)).rsplit(', ', 1)[0]}: "
                    f"{count} generator(s)"
                )
    lines.extend(_exago_cost_warnings(net))

    return "\n".join(lines)
