"""ParaEMT in a router session: EMT studies on a shipped ParaEMT case (chosen at turn 0)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from agentigrid.paraemt_engine import ParaemtEngine, ParaemtSettings
from agentigrid.paraemt_parsers.case import CASES, CaseError, load_network
from agentigrid.router_engine.adapters.emt_base import EmtAdapter


class ParaemtAdapter(EmtAdapter):
    name = "paraemt"
    title = "ParaEMT (electromagnetic transients, fixed time step)"
    synonyms = "EMT, electromagnetic transient, waveform, ParaEMT"
    tool_events = ("bus_fault", "line_trip", "gen_trip", "gov_step", "exc_step")
    event_notes = (
        "At most one event of each type per study, and one reference step (governor or exciter).",
        "bus_fault: the same r_ohm on every faulted path; needs the ParaEMT Develop clone.",
        "line_trip: only together with the study's bus_fault, at its t_off_s (lines, not transformers).",
        "gen_trip together with a bus_fault: not the case's first generator (ParaEMT Develop limit).",
    )

    def __init__(self, case: str, settings: ParaemtSettings, engine: Optional[ParaemtEngine] = None):
        super().__init__(settings.tmax_s)
        self._case = str(case)
        self._settings = settings
        self._eng = engine
        self._net = engine.network if engine else None

    def ready(self) -> Optional[str]:
        if self._eng is not None:
            return None
        why = self._settings.missing()
        if why:
            return why
        if self._case not in CASES:
            return f"unknown ParaEMT case {self._case!r}; shipped cases: {', '.join(CASES)}"
        try:
            self._net = load_network(self._settings.main_dir, self._case)
        except CaseError as exc:
            return str(exc)
        return None

    def settings(self) -> dict:
        from agentigrid.paraemt_engine.settings import VERIFIED_COMMITS
        from agentigrid.router_engine.provenance import commit, file_record, settings_dict
        s = self._settings
        return {**settings_dict(s), "case": self._case,
                "commit_main": commit(s.main_dir), "commit_develop": commit(s.develop_dir),
                "verified_commits": dict(VERIFIED_COMMITS),
                # The wrapper is AgentiGrid's temporary patch: its fingerprint identifies the exact
                # version that ran, also before it is committed.
                "wrapper_sha256": file_record(s.wrapper, "wrapper").get("sha256")}

    def input_files(self) -> list[tuple[Optional[Path], str]]:
        if self._case not in CASES:
            return []
        files = []
        for clone, label in ((self._settings.main_dir, "main"), (self._settings.develop_dir, "Develop")):
            if clone is not None:
                files += [(Path(clone) / "cases" / CASES[self._case][0], f"ParaEMT {label} power flow"),
                          (Path(clone) / "models" / CASES[self._case][1], f"ParaEMT {label} dynamic data")]
        return files

    def _engine(self) -> ParaemtEngine:
        if self._eng is None:
            self._eng = ParaemtEngine(self._settings, self._case, self._net)
        return self._eng

    def network_text(self) -> str:
        return self._engine().network.describe()

    def setup_text(self) -> str:
        s = self._settings
        return (f"Time step {s.ts * 1e6:g} us, results kept every {s.ds_rate} steps "
                f"({s.ts * s.ds_rate * 1e3:g} ms). Loads: constant RLC. Machine speeds in pu of 60 Hz.")
