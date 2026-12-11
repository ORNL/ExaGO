"""P and Q of a load from apparent power or active power and power factor.

Lagging (inductive) loads consume reactive power: Q > 0. Leading
(capacitive) loads supply it: Q < 0. With only P given, the average power
factor of the whole system load is used, and the result says so.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from agentigrid.exago_parsers.matpower_model import MATNetwork


@dataclass
class LoadPower:
    p_mw: float
    q_mvar: float
    pf: float
    note: str

    @property
    def s_mva(self) -> float:
        return math.hypot(self.p_mw, self.q_mvar)


def system_power_factor(net: MATNetwork) -> float:
    """Power factor of the total load of the case (1.0 for no load)."""
    p = sum(b.Pd for b in net.buses if b.type != 4)   # ExaGO leaves out isolated buses
    q = sum(b.Qd for b in net.buses if b.type != 4)
    s = math.hypot(p, q)
    return p / s if s > 0 else 1.0


def load_power(net: MATNetwork, *, s_mva: float | None = None, p_mw: float | None = None,
               pf: float | None = None, leading: bool = False) -> LoadPower:
    """P and Q from (S, pf), (P, pf) or P alone (average system power factor)."""
    if s_mva is not None and p_mw is not None:
        raise ValueError("give 'S' or 'P', not both")
    for name, value in (("S", s_mva), ("P", p_mw)):
        if value is not None and value <= 0:
            raise ValueError(f"'{name}' must be > 0, got {value}")
    note = ""
    if pf is None:
        if p_mw is None:
            raise ValueError("give 'pf' with 'S', or at least 'P'")
        if leading:
            raise ValueError("give 'pf' with 'leading'")
        pf = system_power_factor(net)
        q_sign = 1.0 if sum(b.Qd for b in net.buses if b.type != 4) >= 0 else -1.0
        note = f"average system power factor {pf:.3f} used (assumption)"
    else:
        if not 0 < pf <= 1:
            raise ValueError(f"'pf' must be in (0, 1], got {pf}")
        q_sign = -1.0 if leading else 1.0
    if s_mva is not None:
        p_mw = s_mva * pf
    if p_mw is None:
        raise ValueError("give 'S' or 'P'")
    q = q_sign * p_mw * math.tan(math.acos(pf))
    return LoadPower(p_mw, q, pf, note)


def format_load_power_view(lp: LoadPower) -> str:
    if lp.q_mvar > 0:
        kind = "lagging, consumes Q"
    elif lp.q_mvar < 0:
        kind = "leading, supplies Q"
    else:
        kind = "unity"
    lines = [f"Load power: P = {lp.p_mw:.2f} MW, Q = {lp.q_mvar:.2f} Mvar, "
             f"S = {lp.s_mva:.2f} MVA, power factor {lp.pf:.3f} ({kind})."]
    if lp.note:
        lines.append(f"Note: {lp.note}.")
    lines.append("[add_load_at_bus adds these values to the existing load of the bus; "
                 "report existing, added and resulting values.]")
    return "\n".join(lines) + "\n"
