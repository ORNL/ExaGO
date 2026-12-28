"""GridKit EMT in a router session (case: a study .solver.json, chosen at turn 0)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from agentigrid.gridkit_emt_engine import GridkitEmtEngine, GridkitEmtSettings
from agentigrid.gridkit_emt_parsers.case import CaseError, load_study
from agentigrid.router_engine.adapters.emt_base import EmtAdapter


class GridkitEmtAdapter(EmtAdapter):
    name = "gridkit_emt"
    title = "GridKit EMT (electromagnetic transients, adaptive time step)"
    synonyms = "EMT, electromagnetic transient, waveform, GridKit EMT, TransientSimulation"
    tool_events = ("switch",)
    event_notes = (
        "GridKit EMT has no fault, trip or reference-step event: it opens and closes the case's "
        "Switch devices (listed above), each phase at its next current zero.",
    )

    def __init__(self, study_file: Path, settings: GridkitEmtSettings, engine: Optional[GridkitEmtEngine] = None):
        super().__init__(settings.tmax_s)
        self._study = Path(study_file)
        self._settings = settings
        self._eng = engine

    def ready(self) -> Optional[str]:
        if self._eng is not None:
            return None
        why = self._settings.missing()
        if why:
            return why
        try:
            self._eng = GridkitEmtEngine(self._settings, self._study, load_study(self._study))
        except CaseError as exc:
            return str(exc)
        return None

    def settings(self) -> dict:
        from agentigrid.router_engine.provenance import commit, settings_dict
        return {**settings_dict(self._settings), "commit": commit(self._settings.binary)}

    def input_files(self) -> list[tuple[Optional[Path], str]]:
        files = [(self._study, "GridKit EMT study (.solver.json)")]
        case = getattr(self._eng, "case", None)
        if case is not None:
            files += [(case.case_file, "GridKit EMT case"), (case.state_file, "GridKit EMT state")]
        return files

    def _engine(self) -> GridkitEmtEngine:
        if self._eng is None:
            self._eng = GridkitEmtEngine(self._settings, self._study)
        return self._eng

    def network_text(self) -> str:
        return self._engine().case.describe()

    def setup_text(self) -> str:
        s = self._settings
        return (f"Adaptive time step (IDA), rel_tol {s.rel_tol:g}, recorded every {s.dt_monitor_s * 1e3:g} ms. "
                "Only the buses and machines the case records are reported.")
