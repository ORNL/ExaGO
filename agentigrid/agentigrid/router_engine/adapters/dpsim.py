"""DPsim in a router session (case: a folder of CIM .xml, chosen at turn 0). STRUCTURE ONLY:
no event is wired, and DPsim is not used for study runs."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from agentigrid.dpsim_engine import DpsimEngine, DpsimSettings
from agentigrid.dpsim_parsers import case_files
from agentigrid.router_engine.adapters.emt_base import EmtAdapter


class DpsimAdapter(EmtAdapter):
    name = "dpsim"
    title = "DPsim (EMT / dynamic phasor; structure only)"
    synonyms = "DPsim, dynamic phasor"
    tool_events = ()
    event_notes = ("DPsim is set up for structure only: no event is available, and it reports no "
                   "voltage or speed metrics yet.",)

    def __init__(self, case_dir: Path, settings: DpsimSettings):
        super().__init__(settings.tmax_s)
        self._case = Path(case_dir)
        self._settings = settings
        self._eng: Optional[DpsimEngine] = None

    def ready(self) -> Optional[str]:
        why = self._settings.missing()
        if why:
            return why
        if not self._case.is_dir() or not case_files(self._case):
            return f"no DPsim case: {self._case} is not a folder of CIM .xml files"
        return None

    def settings(self) -> dict:
        from agentigrid.router_engine.provenance import settings_dict
        return settings_dict(self._settings)

    def input_files(self) -> list[tuple[Optional[Path], str]]:
        return [(self._case, "DPsim CIM folder")]

    def _engine(self) -> DpsimEngine:
        if self._eng is None:
            self._eng = DpsimEngine(self._settings, self._case)
        return self._eng

    def network_text(self) -> str:
        files = ", ".join(p.name for p in case_files(self._case))
        return f"DPsim case {self._case.name}: CIM files {files}"

    def setup_text(self) -> str:
        s = self._settings
        return f"Domain {s.domain}, time step {s.ts * 1e6:g} us."
