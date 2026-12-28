"""GridKit EMT engine: a study (agentigrid.emt) -> a TransientSimulation study file -> an EmtResult.

GridKit EMT applies events only to ``Switch`` devices in the case: at a set time, each
switch's input ``open`` is set per phase (1 open, 0 closed; a phase changes at its next
current zero). So:

  switch     available for every Switch in the case (by its id)
  bus_fault, line_trip, gen_trip, gov_step, exc_step
             not available as such: GridKit EMT has no fault, trip or reference-step event.
             They are SKIPPED with the reason; a case that has a switch for them (for
             example a generator breaker) is operated with "switch".

The study file AgentiGrid writes keeps the user's case and state files where they are
(absolute paths) and sets the run length, recording interval, tolerances and events;
the study file's own events are not used.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from agentigrid.emt.events import EmtStudy
from agentigrid.emt.results import EmtResult
from agentigrid.emt.runs import EmtEngine, Prepared, Skip, thread_env
from agentigrid.gridkit_emt_engine.settings import GridkitEmtSettings
from agentigrid.gridkit_emt_parsers.case import EmtCase, load_study
from agentigrid.gridkit_emt_parsers.outputs import read_result

OUTPUT = "output.csv"


class GridkitEmtEngine(EmtEngine):
    tool = "gridkit_emt"

    def __init__(self, settings: GridkitEmtSettings, study_file: Path, case: Optional[EmtCase] = None):
        self.settings = settings
        self.workers = settings.workers
        self.timeout_s = settings.timeout_s
        self.case = case or load_study(study_file)

    def study_json(self, study: EmtStudy, run_dir: Path) -> dict:
        s, c = self.settings, self.case
        by_time: dict[float, dict] = {}
        for e in study.events:
            if e.type != "switch":
                raise Skip(f"GridKit EMT has no {e.type} event: it operates the case's Switch devices only "
                           f"(switches: {', '.join(c.switches) or 'none'})")
            sw = c.switches.get(e.device)
            if sw is None:
                raise Skip(f"no Switch {e.device!r} in the case (switches: {', '.join(c.switches) or 'none'})")
            by_time.setdefault(e.t_s, {})[sw.id] = {"open": [1.0 if e.open else 0.0] * sw.phases}
        out = {"system_model_file": str(c.case_file), "output_file": str(run_dir / OUTPUT),
               "dt_monitor": s.dt_monitor_s, "tmax": study.tmax_s, "rel_tol": s.rel_tol,
               "events": [{"time": t, "devices": d} for t, d in sorted(by_time.items())]}
        if c.state_file is not None:
            out["state_file"] = str(c.state_file)
        if s.abs_tol is not None:
            out["abs_tol"] = s.abs_tol
        return out

    def prepare(self, study: EmtStudy, run_dir: Path) -> Prepared:
        why = self.settings.missing()
        if why:
            raise Skip(why)
        data = self.study_json(study, run_dir)
        path = run_dir / "study.solver.json"
        path.write_text(json.dumps(data, indent=1))
        applied = [f"GridKit EMT {self.settings.binary}, case {self.case.case_file.name}, adaptive step (IDA), "
                   f"rel_tol {self.settings.rel_tol:g}, recorded every {self.settings.dt_monitor_s * 1e3:g} ms"]
        return Prepared([str(self.settings.binary), str(path)], applied, env=thread_env(self.settings.threads))

    def collect(self, run_dir: Path) -> EmtResult:
        return read_result(run_dir / OUTPUT, self.case.bus_kv, self.case.machine_bus)
