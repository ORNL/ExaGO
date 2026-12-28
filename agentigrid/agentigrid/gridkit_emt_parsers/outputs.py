"""The CSV a GridKit EMT run writes (wide layout: "t", then "<class>_<id>_<variable>") turned
into an ``EmtResult``.

* bus_v:      columns "Bus_<number>_v[1]", "[2]", "[3]" (phase voltages, V), turned into the
              space-vector magnitude in pu of the phase peak sqrt(2/3) kV_LL (agentigrid.emt)
* gen_speed:  columns "Machine_<id>_omega" (pu)
Only what the case monitors is in the file.
"""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import numpy as np

from agentigrid.emt.results import EmtResult, space_vector_magnitude

_BUS_V = re.compile(r"^Bus_(\d+)_v\[(\d)\]$")
_OMEGA = re.compile(r"^Machine_(.+)_omega$")


class OutputError(ValueError):
    pass


def read_result(csv_file: Path, bus_kv: dict[int, float],
                machine_bus: dict[str, int] | None = None) -> EmtResult:
    csv_file = Path(csv_file)
    if not csv_file.exists():
        raise OutputError(f"missing GridKit EMT output {csv_file.name}")
    with csv_file.open(newline="") as f:
        rows = list(csv.reader(f))
    if len(rows) < 2 or not rows[0] or rows[0][0].strip() != "t":
        raise OutputError(f"{csv_file.name}: no data or no \"t\" column")
    head = [h.strip() for h in rows[0]]
    data = np.array([r for r in rows[1:] if r], dtype=float)
    t = data[:, 0]
    phases: dict[int, dict[int, np.ndarray]] = {}
    speeds = {}
    for k, name in enumerate(head[1:], 1):
        m = _BUS_V.match(name)
        if m:
            phases.setdefault(int(m.group(1)), {})[int(m.group(2))] = data[:, k]
            continue
        m = _OMEGA.match(name)
        if m:
            speeds[m.group(1)] = data[:, k]
    bus_v = {}
    notes = []
    for bus, p in sorted(phases.items()):
        kv = bus_kv.get(bus, 0.0)
        if set(p) != {1, 2, 3} or kv <= 0:
            notes.append(f"bus {bus}: not three phases or no kV in the case; left out")
            continue
        bus_v[bus] = space_vector_magnitude(p[1], p[2], p[3], base_peak=kv * 1e3 * math.sqrt(2.0 / 3.0))
    gen_bus = {m: b for m, b in (machine_bus or {}).items() if m in speeds and b}
    return EmtResult("gridkit_emt", t, bus_v, speeds, gen_bus, notes=notes)
