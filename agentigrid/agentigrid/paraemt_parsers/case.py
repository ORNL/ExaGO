"""ParaEMT's power-flow case (``cases/pfd_<n>_1_1.json``): buses, generators and lines.

ParaEMT picks events by position in these arrays, not by bus number. This module maps
the numbers a goal uses to those positions; nothing else in AgentiGrid needs positions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# Shipped cases: name used in AgentiGrid -> file in ParaEMT's cases/ folder and ParaEMT's
# systemN (main_step1_simulation.py) -> dynamic data workbook in models/.
CASES = {
    "2gen": ("pfd_4_1_1.json", "2gen_psse/2gen.xlsx"),
    "9": ("pfd_9_1_1.json", "9bus_psse/9bus.xlsx"),
    "39": ("pfd_39_1_1.json", "39bus_psse/39bus.xls"),
    "179": ("pfd_179_1_1.json", "179bus_psse/179bus.xlsx"),
    "240": ("pfd_240_1_1.json", "240bus_psse/240bus.xls"),
    "2area": ("pfd_2area_1_1.json", "2area_psse/twoarea.xls"),
}


class CaseError(ValueError):
    pass


def _s(x) -> str:
    return str(x).strip()


@dataclass(frozen=True)
class ParaemtNetwork:
    case: str
    file: Path
    bus_num: tuple[int, ...]
    bus_name: tuple[str, ...]
    bus_basekv: tuple[float, ...]
    gen_bus: tuple[int, ...]
    gen_id: tuple[str, ...]
    line_from: tuple[int, ...]
    line_to: tuple[int, ...]
    line_id: tuple[str, ...]
    n_xfmr: int
    n_load: int
    n_ibr: int

    # ---------------------------------------------------------------- positions
    def bus_index(self, bus: int) -> int:
        try:
            return self.bus_num.index(int(bus))
        except ValueError:
            raise CaseError(f"bus {bus} is not in ParaEMT case {self.case}") from None

    def gen_index(self, bus: int, gen_id: Optional[str] = None) -> int:
        hits = [k for k, b in enumerate(self.gen_bus) if b == int(bus)
                and (gen_id is None or self.gen_id[k] == _s(gen_id))]
        if not hits:
            raise CaseError(f"no generator at bus {bus}{' with id ' + gen_id if gen_id else ''} "
                            f"in ParaEMT case {self.case}")
        if len(hits) > 1:
            ids = ", ".join(self.gen_id[k] for k in hits)
            raise CaseError(f"bus {bus} has {len(hits)} generators (ids {ids}): give \"id\"")
        return hits[0]

    def line_index(self, a: int, b: int, line_id: Optional[str] = None) -> int:
        hits = [k for k in range(len(self.line_from))
                if {self.line_from[k], self.line_to[k]} == {int(a), int(b)}
                and (line_id is None or self.line_id[k] == _s(line_id))]
        if not hits:
            raise CaseError(f"no line {a}-{b}{' id ' + line_id if line_id else ''} in ParaEMT case {self.case} "
                            "(transformers cannot be tripped)")
        if len(hits) > 1:
            raise CaseError(f"{len(hits)} lines {a}-{b} (ids {', '.join(self.line_id[k] for k in hits)}): give \"id\"")
        return hits[0]

    # ---------------------------------------------------------------- for the LLM
    def describe(self, max_items: int = 60) -> str:
        def cut(items):
            items = list(items)
            return ", ".join(items[:max_items]) + (f", ... ({len(items)} in all)" if len(items) > max_items else "")
        gens = cut(f"{b} {i}" for b, i in zip(self.gen_bus, self.gen_id))
        return (f"ParaEMT case {self.case} ({self.file.name}): {len(self.bus_num)} buses, "
                f"{len(self.gen_bus)} generators, {len(self.line_from)} lines, {self.n_xfmr} transformers, "
                f"{self.n_load} loads, {self.n_ibr} inverter-based resources.\n"
                f"Buses: {cut(str(b) for b in self.bus_num)}\n"
                f"Generators (bus id): {gens}")


def load_network(paraemt_dir: Path, case: str) -> ParaemtNetwork:
    case = str(case)
    if case not in CASES:
        raise CaseError(f"unknown ParaEMT case {case!r}; shipped cases: {', '.join(CASES)}")
    path = Path(paraemt_dir) / "cases" / CASES[case][0]
    if not path.exists():
        raise CaseError(f"ParaEMT case file not found: {path}")
    d = json.loads(path.read_text())
    return ParaemtNetwork(
        case=case, file=path,
        bus_num=tuple(int(x) for x in d["bus_num"]), bus_name=tuple(_s(x) for x in d["bus_name"]),
        bus_basekv=tuple(float(x) for x in d["bus_basekV"]),
        gen_bus=tuple(int(x) for x in d["gen_bus"]), gen_id=tuple(_s(x) for x in d["gen_id"]),
        line_from=tuple(int(x) for x in d["line_from"]), line_to=tuple(int(x) for x in d["line_to"]),
        line_id=tuple(_s(x) for x in d["line_id"]),
        n_xfmr=len(d.get("xfmr_from") or []), n_load=len(d.get("load_bus") or []),
        n_ibr=len(d.get("ibr_bus") or []))
