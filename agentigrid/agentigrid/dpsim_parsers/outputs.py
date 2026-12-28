"""DPsim case folder and log (STRUCTURE ONLY: the log format below is not yet confirmed by a run).

Expected log (dpsimpy Logger, CSV): a "time" column, then one column per logged value,
"<node>.V_<k>" for the k-th entry of a node voltage (EMT three-phase: k = 0, 1, 2), in V.
Node voltages are not turned into pu here: the CIM base voltages are not read yet, so
bus_v stays empty and the result says so. Machine speeds are not logged.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from agentigrid.emt.results import EmtResult


class OutputError(ValueError):
    pass


def case_files(case_dir: Path) -> list[Path]:
    return sorted(Path(case_dir).glob("*.xml"))


def read_result(log_csv: Path) -> EmtResult:
    log_csv = Path(log_csv)
    if not log_csv.exists():
        raise OutputError(f"missing DPsim log {log_csv}")
    with log_csv.open(newline="") as f:
        rows = list(csv.reader(f))
    if len(rows) < 2 or rows[0][0].strip().lower() != "time":
        raise OutputError(f"{log_csv.name}: no data or no time column")
    data = np.array([r for r in rows[1:] if r], dtype=float)
    return EmtResult("dpsim", data[:, 0], notes=[
        f"DPsim log has {len(rows[0]) - 1} columns; bus voltages are not turned into pu yet "
        "(CIM base voltages not read), so no voltage metrics"])
