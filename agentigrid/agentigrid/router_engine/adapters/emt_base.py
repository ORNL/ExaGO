"""What the EMT tools (ParaEMT, GridKit EMT, DPsim) share in a router session.

Each EMT tool has one action, ``<tool>_run``, with a list of studies in the shared format
(agentigrid.emt.events). The studies run in parallel, one process each, through the
tool's engine; the result shown to the LLM is, per study, what was simulated and the
metrics AgentiGrid computed from the waveforms, or SKIPPED / FAILED with the reason.

EMT tools are standalone: they start from their own case's operating point, not from
an ExaGO steady state. AgentiGrid sets no pass/fail limit on an EMT run (no check is
recorded). The EMT verdict text in the card is a placeholder (prompts/router EMT_VERDICT)
until Selma writes it.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from agentigrid.emt.events import StudyError, parse_studies
from agentigrid.emt.runs import FAILED, OK, SKIPPED, EmtEngine, RunOutcome, run_studies
from agentigrid.logging_setup import log_scope
from agentigrid.prompts.router.system_prompt import EMT_VERDICT
from agentigrid.router_engine.adapters.base import ActionResult, Context, ToolAdapter

logger = logging.getLogger("agentigrid.router_engine.adapters.emt")

_EVENT_HELP = {
    "bus_fault": '{"type": "bus_fault", "bus": <bus>, "t_on_s": <s>, "t_off_s": <s>, '
                 '"phases": "abcg", "r_ohm": <ohm>}',
    "line_trip": '{"type": "line_trip", "from": <bus>, "to": <bus>, "id": "<id>", "t_s": <s>}',
    "gen_trip": '{"type": "gen_trip", "bus": <bus>, "id": "<id>", "t_s": <s>}',
    "gov_step": '{"type": "gov_step", "bus": <bus>, "id": "<id>", "t_s": <s>, "delta_pu": <pu>}',
    "exc_step": '{"type": "exc_step", "bus": <bus>, "id": "<id>", "t_s": <s>, "delta_pu": <pu>}',
    "switch": '{"type": "switch", "device": "<switch id>", "t_s": <s>, "open": true|false}',
}


class EmtAdapter(ToolAdapter):
    """Base of the EMT tool adapters. Subclasses set the class fields and ``_engine``."""

    standalone = True
    tool_events: tuple[str, ...] = ()          # event types the tool has
    event_notes: tuple[str, ...] = ()          # what limits them (from the engine)

    def __init__(self, default_tmax_s: float):
        self._tmax = default_tmax_s
        self._dir: Optional[Path] = None
        self._quiet = False

    @property
    def action(self) -> str:
        return f"{self.name}_run"

    @property
    def actions(self) -> tuple[str, ...]:              # type: ignore[override]
        return (self.action,)

    # ------------------------------------------------------------------ subclass hooks
    def _engine(self) -> EmtEngine:
        raise NotImplementedError

    def network_text(self) -> str:
        raise NotImplementedError

    def setup_text(self) -> str:
        """Case, time step, solver: one line for the card."""
        return ""

    # ------------------------------------------------------------------
    def start(self, session_dir: Path, goal: str, quiet: bool) -> None:
        self._dir = Path(session_dir) / self.name
        self._quiet = quiet

    def card(self) -> str:
        events = "\n".join(f"    {_EVENT_HELP[e]}" for e in self.tool_events) or "    (none: runs without events only)"
        notes = "".join(f"\n- {n}" for n in self.event_notes)
        eng = self._engine()
        return f"""\
TOOL: {self.title}
{self.network_text()}
{self.setup_text()}
It starts from its own case's operating point (not from an ExaGO steady state).
Action (one or more studies; they run at the same time, {eng.workers} at a time):
{{"action": "{self.action}",
 "check": "<what the latest result shows>", "decision": "proceed",
 "studies": [{{"label": "<short label>", "tmax_s": <run length, s; default {self._tmax:g}>,
              "events": [<event>, ...]}}, ...],
 "reasoning": "<why, from your check>"}}
Events this tool has (bus and generator numbers as in the case above; times in s):
{events}{notes}
- An event the tool does not have, or cannot apply as asked, is SKIPPED with the reason;
  do not ask for a different event in its place.
- AgentiGrid reports, per study: the lowest and highest bus voltage (pu, three-phase
  magnitude) and where, the voltage at the end, how long after the last event every bus
  is back at or above 0.9 pu, and the largest machine speed deviation (pu).
Verdict:
{EMT_VERDICT}"""

    def handle(self, action: str, data: dict, ctx: Context) -> ActionResult:
        with log_scope(logger, "Router EMT action", turn=ctx.turn, tool=self.name):
            try:
                studies = parse_studies(data, self._tmax)
            except StudyError as exc:
                return ActionResult(feedback=f"{action}: {exc}")
            out_dir = (self._dir or ctx.session_dir / self.name) / f"turn_{ctx.turn:03d}"
            outcomes = run_studies(self._engine(), studies, out_dir, ctx.print)
            return self._result(outcomes, out_dir)

    def _result(self, outcomes: list[RunOutcome], out_dir: Path) -> ActionResult:
        n_ok = sum(o.status == OK for o in outcomes)
        n_skip = sum(o.status == SKIPPED for o in outcomes)
        n_fail = sum(o.status == FAILED for o in outcomes)
        verdict = (f"{self.title.split(' (')[0]}: {n_ok} run, {n_skip} SKIPPED, {n_fail} FAILED "
                   f"({len(outcomes)} studies)")
        text = "\n\n".join([verdict] + [o.text() for o in outcomes])
        summary = [{"label": o.study.label, "study": o.study.describe(), "status": o.status,
                    "reason": o.reason, "run_dir": str(o.run_dir), "wall_s": round(o.wall_s, 3),
                    "applied": o.applied, "metrics": o.metrics} for o in outcomes]
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
        what = "; ".join(o.study.label for o in outcomes)
        return ActionResult(text=text, verdict=verdict, passed=None,
                            record={"emt_runs": summary},
                            row={"tool": self.name, "state": "-", "what": what, "result": verdict})
