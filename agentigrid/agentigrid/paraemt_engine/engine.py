"""ParaEMT engine: a study (agentigrid.emt) -> the wrapper's run.json -> an EmtResult.

What ParaEMT can do, and how a study maps to it (ParaEMT's own variables):

  bus_fault  Develop branch only: busfault_t, busfault_tlen, fault_bus_idx, busfault_type
             (phases ag=1 bg=2 cg=3 abg=4 bcg=5 cag=6 ab=7 bc=8 ca=9 abc=10 abcg=11) and
             busfault_r (ohm, the same value on every faulted path). One per study.
  line_trip  Develop only, with the study's bus fault, tripped when that fault clears
             (fault_tripline, fault_line_idx). Lines only, not transformers.
  gen_trip   t_gentrip, i_gentrip. One per study. Main branch, or Develop when the study
             also has a bus fault (not generator position 0 there: Develop's MergeMacG
             skips it with ``if i_gentrip:``).
  gov_step / exc_step  StepChange (t_sc, i_gen_sc, flag_exc_gov, dsp). One per study.
  switch     not available (ParaEMT has no switch devices).

Everything else is SKIPPED with the reason. Bus, generator and line numbers are turned
into ParaEMT's array positions here (agentigrid.paraemt_parsers.case); the wrapper
checks each position against its number again before it runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from agentigrid.emt.events import EmtStudy
from agentigrid.emt.results import EmtResult
from agentigrid.emt.runs import EmtEngine, Prepared, Skip
from agentigrid.paraemt_engine.settings import VERIFIED_COMMITS, ParaemtSettings
from agentigrid.paraemt_parsers.case import CaseError, ParaemtNetwork, load_network
from agentigrid.paraemt_parsers.outputs import read_result

FAULT_TYPE = {"ag": 1, "bg": 2, "cg": 3, "abg": 4, "bcg": 5, "cag": 6,
              "ab": 7, "bc": 8, "ca": 9, "abc": 10, "abcg": 11}
EVENTS = ("bus_fault", "line_trip", "gen_trip", "gov_step", "exc_step")


class ParaemtEngine(EmtEngine):
    tool = "paraemt"

    def __init__(self, settings: ParaemtSettings, case: str, network: Optional[ParaemtNetwork] = None):
        self.settings = settings
        self.case = str(case)
        self.workers = settings.workers
        self.timeout_s = settings.timeout_s
        self.network = network or load_network(settings.main_dir, self.case)
        self._commit_notes: dict[str, Optional[str]] = {}

    def commit_warning(self, branch: str, clone: Optional[Path]) -> Optional[str]:
        """A warning when *clone* is not at the commit the wrapper's time loop was checked
        against (the wrapper is a copy of ParaEMT's script); None when it is."""
        if branch not in self._commit_notes:
            from agentigrid.router_engine.registry import full_commit
            found = full_commit(clone)
            want = VERIFIED_COMMITS.get(branch)
            self._commit_notes[branch] = None if found and want and found == want else (
                f"WARNING: ParaEMT {branch} ({clone}) is at commit {found[:8] if found else 'unknown'}; "
                f"AgentiGrid's wrapper copies ParaEMT's time loop and was checked against "
                f"{want[:8] if want else 'no commit'} only, so the run may differ from ParaEMT's own script")
        return self._commit_notes[branch]

    # ------------------------------------------------------------------
    def request(self, study: EmtStudy) -> dict:
        """The wrapper's run.json for *study*; raises Skip when ParaEMT cannot do it."""
        s = self.settings
        by_type: dict[str, list] = {}
        for e in study.events:
            by_type.setdefault(e.type, []).append(e)
        for kind in by_type:
            if kind not in EVENTS:
                raise Skip(f"ParaEMT has no {kind} event")
        for kind, evs in by_type.items():
            if len(evs) > 1:
                raise Skip(f"ParaEMT has one {kind} per run, the study asks for {len(evs)}")
        if "gov_step" in by_type and "exc_step" in by_type:
            raise Skip("ParaEMT has one reference step per run (governor or exciter)")
        net = self.network
        ev: dict = {}
        try:
            fault = (by_type.get("bus_fault") or [None])[0]
            if fault:
                ev["bus_fault"] = {"bus": fault.bus, "bus_idx": net.bus_index(fault.bus),
                                   "t_on": fault.t_s, "duration": fault.t_off_s - fault.t_s,
                                   "type": FAULT_TYPE[fault.phases], "r_ohm": [fault.r_ohm] * 6}
            line = (by_type.get("line_trip") or [None])[0]
            if line:
                if not fault:
                    raise Skip("ParaEMT trips a line only together with a bus fault, when the fault clears")
                if abs(line.t_s - fault.t_off_s) > 0.5 * s.ts:
                    raise Skip(f"ParaEMT trips the line when the fault clears ({fault.t_off_s:g} s), "
                               f"not at {line.t_s:g} s")
                ev["line_trip"] = {"from": line.bus, "to": line.to_bus,
                                   "line_idx": net.line_index(line.bus, line.to_bus, line.id)}
            trip = (by_type.get("gen_trip") or [None])[0]
            if trip:
                k = net.gen_index(trip.bus, trip.id)
                if fault and k == 0:
                    raise Skip("ParaEMT Develop (needed for the bus fault) does not remove generator "
                               f"position 0 ({net.gen_bus[0]} {net.gen_id[0]}) from the network when it trips")
                ev["gen_trip"] = {"bus": trip.bus, "gen_idx": k, "t": trip.t_s}
            step = (by_type.get("gov_step") or by_type.get("exc_step") or [None])[0]
            if step:
                ev["step"] = {"bus": step.bus, "gen_idx": net.gen_index(step.bus, step.id), "t": step.t_s,
                              "kind": "gov" if step.type == "gov_step" else "exc", "delta": step.delta_pu}
        except CaseError as exc:
            raise Skip(str(exc)) from None
        develop = "bus_fault" in ev
        if develop and (s.develop_dir is None or not (s.develop_dir / "psutils.py").exists()):
            raise Skip(f"a bus fault needs the ParaEMT Develop clone (paraemt.develop_dir = {s.develop_dir})")
        return {"paraemt_dir": str(s.develop_dir if develop else s.main_dir),
                "branch": "develop" if develop else "main", "case": self.case,
                "ts": s.ts, "tlen": study.tmax_s, "ds_rate": s.ds_rate, "net_mode": "lu", "events": ev}

    def prepare(self, study: EmtStudy, run_dir: Path) -> Prepared:
        why = self.settings.missing()
        if why:
            raise Skip(why)
        req = self.request(study)
        (run_dir / "run.json").write_text(json.dumps(req, indent=1))
        applied = [f"ParaEMT {req['branch']} ({req['paraemt_dir']}), case {self.case}, "
                   f"time step {req['ts'] * 1e6:g} us, results every {req['ds_rate']} steps"]
        warning = self.commit_warning(req["branch"], Path(req["paraemt_dir"]))
        if warning:
            applied.append(warning)
        cmd = [str(self.settings.python), "-I", str(self.settings.wrapper), str(run_dir / "run.json")]
        return Prepared(cmd, applied, env=None)

    def collect(self, run_dir: Path) -> EmtResult:
        res_file = run_dir / "result.json"
        if not res_file.exists():
            raise RuntimeError("the wrapper wrote no result.json")
        info = json.loads(res_file.read_text())
        if info.get("status") != "ok":
            raise RuntimeError(info.get("error") or "ParaEMT run failed")
        res = read_result(run_dir)
        res.notes += [f"ParaEMT applied: {a}" for a in info.get("applied", [])]
        res.notes.append(f"ParaEMT steps {info.get('steps')}, init {info.get('init_s')} s, "
                         f"loop {info.get('loop_s')} s")
        return res
