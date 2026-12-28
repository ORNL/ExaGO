"""The CSVs a ParaEMT run writes (the AgentiGrid wrapper, same headers as ParaEMT's step 2)
turned into an ``EmtResult``.

* time:       emt_x.csv, column "Time"
* bus_v:      emt_3phaseV.csv, columns "<bus>_<name>_Va|Vb|Vc", pu of the phase peak, turned
              into the space-vector magnitude (agentigrid.emt.results)
* gen_speed:  emt_x.csv, columns "<bus>_<id>_w", rad/s, divided by 2 pi f (60 Hz unless given)
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from agentigrid.emt.results import EmtResult, space_vector_magnitude


class OutputError(ValueError):
    pass


def _read(path: Path) -> tuple[list[str], np.ndarray]:
    if not path.exists():
        raise OutputError(f"missing ParaEMT output {path.name}")
    with path.open(newline="") as f:
        rows = list(csv.reader(f))
    if len(rows) < 2:
        raise OutputError(f"{path.name} has no data")
    return rows[0], np.array(rows[1:], dtype=float)


def read_result(run_dir: Path, freq_hz: float = 60.0) -> EmtResult:
    run_dir = Path(run_dir)
    head_x, x = _read(run_dir / "emt_x.csv")
    if head_x[0] != "Time":
        raise OutputError("emt_x.csv has no Time column")
    t = x[:, 0]

    head_v, v = _read(run_dir / "emt_3phaseV.csv")
    if v.shape[0] != len(t):
        raise OutputError(f"emt_3phaseV.csv has {v.shape[0]} rows, emt_x.csv {len(t)}")
    phases: dict[int, dict[str, np.ndarray]] = {}
    for k, name in enumerate(head_v):
        bus, _, ph = name.partition("_")[0], None, name.rsplit("_", 1)[-1]
        phases.setdefault(int(bus), {})[ph] = v[:, k]
    bus_v = {}
    for bus, p in phases.items():
        if set(p) != {"Va", "Vb", "Vc"}:
            raise OutputError(f"bus {bus}: phases {sorted(p)} in emt_3phaseV.csv")
        bus_v[bus] = space_vector_magnitude(p["Va"], p["Vb"], p["Vc"])

    w_base = 2.0 * math.pi * freq_hz
    gen_speed, gen_bus = {}, {}
    for k, name in enumerate(head_x):
        key, _, var = name.rpartition("_")
        if var == "w" and key.count("_") == 1:
            bus, gid = key.split("_")
            gen_speed[f"{int(bus)} {gid.strip()}"] = x[:, k] / w_base
            gen_bus[f"{int(bus)} {gid.strip()}"] = int(bus)
    return EmtResult("paraemt", t, bus_v, gen_speed, gen_bus)
