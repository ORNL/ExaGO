"""DPsim engine, STRUCTURE ONLY: a study -> the wrapper's run.json -> an EmtResult.

The user keeps DPsim for the backend structure, not for study runs (2026-12-28). So:

  events     none are wired: every event is SKIPPED ("not wired in AgentiGrid")
  run        a study with no event runs the CIM case as it is (never run so far)

A case is a folder of CIM (CGMES) .xml files.
"""

from __future__ import annotations

import json
from pathlib import Path

from agentigrid.dpsim_engine.settings import DpsimSettings
from agentigrid.dpsim_parsers.outputs import read_result
from agentigrid.emt.events import EmtStudy
from agentigrid.emt.results import EmtResult
from agentigrid.emt.runs import EmtEngine, Prepared, Skip


class DpsimEngine(EmtEngine):
    tool = "dpsim"

    def __init__(self, settings: DpsimSettings, case_dir: Path):
        self.settings = settings
        self.case_dir = Path(case_dir)
        self.workers = settings.workers
        self.timeout_s = settings.timeout_s

    def prepare(self, study: EmtStudy, run_dir: Path) -> Prepared:
        why = self.settings.missing()
        if why:
            raise Skip(why)
        if study.events:
            raise Skip("DPsim events are not wired in AgentiGrid (DPsim is kept for structure only)")
        req = {"case_dir": str(self.case_dir), "domain": self.settings.domain, "ts": self.settings.ts,
               "tmax": study.tmax_s}
        (run_dir / "run.json").write_text(json.dumps(req, indent=1))
        return Prepared([str(self.settings.python), "-I", str(self.settings.wrapper), str(run_dir / "run.json")],
                        [f"DPsim {self.settings.domain}, case {self.case_dir.name}, "
                         f"time step {self.settings.ts * 1e6:g} us"])

    def collect(self, run_dir: Path) -> EmtResult:
        info = json.loads((run_dir / "result.json").read_text())
        if info.get("status") != "ok":
            raise RuntimeError(info.get("error") or "DPsim run failed")
        return read_result(run_dir / "logs" / "dpsim.csv")
