"""Router agent loop: one goal -> the tools it needs, one action per turn (``--tool router``).

The router knows no tool. Each tool comes as an adapter (``router_engine/adapters``)
that gives a card for the system prompt, handlers for its actions, the checks those
actions need, and the work it still has pending. The LLM picks one JSON action per
turn; the router sends it to the adapter that owns it. Tools exchange nothing but
steady states (``state.py``): ExaGO makes them, every tool works from the latest or
the best one. "Best" follows the goal's objectives, extracted once at the start the
same way the ExaGO agent does it.

Every action after the first carries the agent's "check" of the latest result and its
"decision" (proceed or stop). The code holds the gate: after a failed check no further
tool action is accepted unless the goal says to continue after a failure.

Outputs, one folder per session: ``journal.json`` (every turn, every result),
``log.txt`` (the same as text, with the agent's check, decision and reasoning and the
final answer in full), ``llm_transcript.txt`` / ``.jsonl`` (every LLM call: the prompt
it was given and its reply, word for word), ``analysis.txt`` (the final engineering
analysis), ``summary.txt`` (one row per action and the overall verdict),
``system_prompt.txt`` and each tool's own files.

Tool selection (turn 0): with ``offers`` (selection.py) instead of ready-made adapters,
the LLM first chooses the tools and their cases from the goal, replaces a tool the goal
asks for that is not available by one of the same kind, or stops with cannot_run
(``no_capable_tool``) when no available tool can do what the goal needs.

LLM calls use the shared retry (``llm.retry``, backends/retry.py), as the ExaGO and
GridKit loops do: transient errors are retried, and a terminal API error ends the
session as ``api_error`` (exit 3) or ``quota_exhausted`` (exit 4). The journal records
what is needed to repeat the session: the LLM settings, every failed LLM attempt,
each tool's settings (with its commit) and the input files with their SHA-256.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from agentigrid.backends.retry import EXIT_CODES, LLMCallFailed, complete_with_retry
from agentigrid.config import AppConfig
from agentigrid.exago_engine.objective_parser import build_objective_extraction_prompt, parse_objective_extraction
from agentigrid.llm_settings import collect_llm_settings, format_llm_settings
from agentigrid.logging_setup import log_scope
from agentigrid.prompts.router import build_analysis_prompt, build_system_prompt
from agentigrid.prompts.router.system_prompt import HIL
from agentigrid.router_engine.adapters.base import ActionResult, Context, ToolAdapter
from agentigrid.router_engine.provenance import file_records
from agentigrid.router_engine.selection import (Offer, Selection, build_selection_prompt, check_selection,
                                                mode_from)
from agentigrid.router_engine.state import METRICS, Objective, StateStore
from agentigrid.token_usage import TokenLedger

logger = logging.getLogger("agentigrid.router_engine.agent_loop")

DEFAULT_MAX_TURNS = 20
_MAX_CONSECUTIVE_PARSE_FAILURES = 3
_MAX_CONSECUTIVE_REFUSALS = 3       # replies refused in a row before the session stops
_MAX_SELECTION_TRIES = 3            # turn-0 tool selection replies before the session stops
_DECISIONS = ("proceed", "stop")
# A goal that asks to go on after a failed comparison or check.
_CONTINUE_ON_FAIL_RE = re.compile(
    r"\b(even if|regardless of|despite|whether or not|continue (?:after|on|if|when|even))\b"
    r"[^.]{0,80}\b(fail\w*|mismatch\w*|differ\w*|disagree\w*|match\w*)", re.IGNORECASE)


@dataclass
class RouterSession:
    goal: str
    session_dir: Path
    tools: list[str] = field(default_factory=list)
    termination_reason: str = ""
    error: Optional[str] = None
    final_answer: Optional[dict] = None
    overall_verdict: str = ""
    objectives: list[dict] = field(default_factory=list)
    analysis: Optional[str] = None
    journal_path: Optional[Path] = None
    log_path: Optional[Path] = None
    summary_path: Optional[Path] = None
    analysis_path: Optional[Path] = None
    transcript_path: Optional[Path] = None
    token_ledger: TokenLedger = field(default_factory=TokenLedger)
    rows: list[dict] = field(default_factory=list)          # summary.txt
    checks: list[tuple[str, bool]] = field(default_factory=list)   # (what, passed)
    selection: Optional[dict] = None      # turn 0: tools, cases, replacements, mode (or cannot_run)
    mode: str = ""                        # the session's mode (prompts/router MODES)


class RouterAgentLoop:
    def __init__(self, cfg: AppConfig, adapters: Optional[list[ToolAdapter]] = None,
                 max_turns: int = DEFAULT_MAX_TURNS, workdir: Path | None = None, backend=None,
                 quiet: bool = False, sleep: Callable[[float], None] = time.sleep,
                 offers: Optional[list[Offer]] = None,
                 adapter_factory: Optional[Callable[[Selection], list[ToolAdapter]]] = None):
        """Give either *adapters* (tools chosen beforehand) or *offers* and *adapter_factory*
        (the LLM chooses the tools at turn 0; selection.catalog / selection.make_adapters)."""
        if (adapters is None) == (offers is None):
            raise ValueError("give either adapters or offers")
        if offers is not None and adapter_factory is None:
            raise ValueError("offers need an adapter_factory")
        self._cfg = cfg
        self._offered = adapters or []
        self._offers = offers
        self._factory = adapter_factory
        self._max_turns = max_turns
        self._workdir = Path(workdir) if workdir else Path(cfg.output.workdir) / "router"
        if backend is None:
            from agentigrid.backends import create_backend
            backend = create_backend(cfg.llm)
        self._backend = backend
        self._quiet = quiet
        self._sleep = sleep                    # waits between LLM retries (tests pass a fake)

    def _print(self, msg: str) -> None:
        if not self._quiet:
            print(msg, flush=True)
        logger.info(msg)

    # ------------------------------------------------------------------
    @log_scope(logger, "Router session")
    def run(self, goal: str) -> RouterSession:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._dir = self._workdir / f"session_{stamp}"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._goal = goal
        self._continue_on_fail = bool(_CONTINUE_ON_FAIL_RE.search(goal))
        self._entries: list[dict] = []
        self._log = self._dir / "log.txt"
        self._transcript = self._dir / "llm_transcript.txt"
        self._transcript_jsonl = self._dir / "llm_transcript.jsonl"
        self._calls = 0
        self._store = StateStore()
        self._stopped: Optional[str] = None
        self._complete_refused = False
        self._has_result = False
        self._watch = False
        self._attention: list[str] = []
        self._tools: list[ToolAdapter] = []
        self._llm_events: list[dict] = []           # failed LLM attempts (backends/retry.py)
        self._replacements: list[dict] = []
        self._selected_mode = ""           # the mode chosen at turn 0
        self._mode = ""                    # the mode of the tools that started
        self._llm_settings = collect_llm_settings(self._cfg.llm, self._backend)
        session = RouterSession(goal=goal, session_dir=self._dir, log_path=self._log,
                                transcript_path=self._transcript)
        self._session = session
        self._write_log(f"AgentiGrid router session {stamp}\nGoal: {goal}\n"
                        f"{format_llm_settings(self._llm_settings)}\nTurn limit: {self._max_turns}")
        try:
            self._run(session)
        except Exception as exc:
            session.termination_reason = "error"
            session.error = f"{type(exc).__name__}: {exc}"
            logger.exception("Router session failed")
            self._add(0, "error", "session failed", result_text=session.error)
        finally:
            for t in self._tools:
                try:
                    t.close()
                except Exception:                    # noqa: BLE001 - keep closing the others
                    logger.exception("Closing %s failed", t.name)
            try:
                self._analysis(session)
            except Exception as exc:                 # noqa: BLE001 - the records still get written
                logger.exception("Final analysis failed")
                session.analysis = f"(final analysis failed: {type(exc).__name__}: {exc})"
            self._finalize(session)
        return session

    def _call(self, phase: str, turn: int, system_prompt: str, user_prompt: str, system_name: str):
        """One LLM call with the shared retry (llm.retry), recorded word for word in the
        transcript. Failed attempts go to the journal's llm_events, tokens of the answer
        only to the ledger. Raises LLMCallFailed on a terminal error."""
        def on_event(event: dict) -> None:
            self._llm_events.append({"phase": phase, "turn": turn, **event})
            if event["outcome"] == "retry":
                self._print(f"[LLM] {phase} call failed ({event['error_kind']}): {event['error'][:160]} "
                            f"- retry in {event['wait_s']:g} s")

        response = complete_with_retry(self._backend, system_prompt, user_prompt, self._cfg.llm.retry,
                                       on_event=on_event, sleep=self._sleep)
        self._session.token_ledger.record(phase, response, turn, prompt_chars=len(system_prompt) + len(user_prompt))
        self._calls += 1
        rec = {"call": self._calls, "phase": phase, "turn": turn, "system_prompt": system_name,
               "user_prompt": user_prompt, "reply": response.raw_text,
               "prompt_tokens": getattr(response, "prompt_tokens", None),
               "completion_tokens": getattr(response, "completion_tokens", None),
               "timestamp": datetime.now().isoformat(timespec="seconds")}
        with self._transcript_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        with self._transcript.open("a", encoding="utf-8") as f:
            f.write(f"\n{'#' * 78}\n# LLM call {self._calls}: {phase}, turn {turn} "
                    f"(system prompt: {system_name})\n{'#' * 78}\n"
                    f"--- PROMPT ---\n{user_prompt}\n--- REPLY ---\n{response.raw_text}\n")
        return response

    def _run(self, session: RouterSession) -> None:
        if self._offers is not None:
            adapters = self._select(session)
            if adapters is None:
                return
            self._offered = adapters
        not_ready: list[str] = []
        for t in self._offered:
            why = t.ready()
            if why:
                self._print(f"[Session] {t.title}: not available ({why})")
                self._add(0, "tool", f"{t.name} not available", result_text=why)
                not_ready.append(f"{t.name}: {why}")
                continue
            t.start(self._dir, self._goal, self._quiet)
            self._tools.append(t)
        session.tools = [t.name for t in self._tools]
        self._has_exago = any(t.name == "exago" for t in self._tools)
        # Watch session: a tool that watches a running simulation (HIL watch). Standalone
        # tools (EMT) start from their own case and need no ExaGO steady state.
        self._watch = any(getattr(t, "watch", False) for t in self._tools)
        if not self._tools:
            session.termination_reason = "not_run"
            session.overall_verdict = ("OVERALL VERDICT: NOT RUN — no tool could be started: "
                                       + ("; ".join(not_ready) or "no tool given") + ".")
            return
        if not self._has_exago and not any(getattr(t, "standalone", False) for t in self._tools):
            session.termination_reason = "not_run"
            session.overall_verdict = "OVERALL VERDICT: NOT RUN — no ExaGO case: the tools work from ExaGO steady states."
            return
        self._owner = {a: t for t in self._tools for a in t.actions}
        self._print(f"[Session] Tools: {', '.join(t.title for t in self._tools)} -> {self._dir}")
        self._add(0, "tools", ", ".join(session.tools),
                  result_text="\n".join(f"{t.name}: {t.title}" for t in self._tools))
        self._mode = HIL if self._watch else mode_from(
            self._has_exago,
            any(t.name != "exago" and not getattr(t, "standalone", False) for t in self._tools),
            any(getattr(t, "standalone", False) for t in self._tools))
        session.mode = self._mode
        if self._selected_mode and self._selected_mode != self._mode:
            # A chosen tool could not start: the prompt follows the tools that did.
            msg = (f"mode {self._selected_mode} chosen, {self._mode} used: "
                   + ("; ".join(not_ready) or "the started tools differ"))
            self._print(f"[Session] {msg}")
            self._add(0, "mode", msg)
        if self._has_exago and not self._watch and not self._objectives(session):
            return
        system_prompt = build_system_prompt([(t.title, t.synonyms, t.card()) for t in self._tools],
                                            mode=self._mode)
        (self._dir / "system_prompt.txt").write_text(system_prompt)
        latest: Optional[str] = None
        feedback: Optional[str] = None
        parse_failures = 0
        refusals = 0
        for turn in range(1, self._max_turns + 1):
            with log_scope(logger, "Router turn", turn=turn):
                user_prompt = self._user_prompt(latest, feedback, turn)
                feedback = None
                self._print(f"[Turn {turn}] Asking {self._backend.name()} ({self._cfg.llm.model})...")
                try:
                    response = self._call("search", turn, system_prompt, user_prompt, "system_prompt.txt")
                except LLMCallFailed as exc:
                    self._llm_failed(session, turn, exc)
                    break
                data = response.json_data
                if data is None:
                    parse_failures += 1
                    self._add(turn, "error", "reply was not JSON", result_text=(response.raw_text or "")[:2000])
                    if parse_failures >= _MAX_CONSECUTIVE_PARSE_FAILURES:
                        session.termination_reason = "parse_failures"
                        break
                    feedback = "Your reply was not a valid JSON object. Reply with exactly one JSON object."
                    continue
                parse_failures = 0
                action = str(data.get("action", "")).lower()
                feedback = self._gate(action, data)
                if feedback:
                    refusals += 1
                    self._add(turn, "error", feedback, request=data)
                    self._print(f"[Turn {turn}] {feedback}")
                    if refusals >= _MAX_CONSECUTIVE_REFUSALS:
                        session.termination_reason = "format_errors"
                        session.error = (f"{refusals} replies in a row were refused; the last reason: {feedback}")
                        break
                    continue
                if action == "complete":
                    done, feedback = self._complete(turn, data)
                    if done:
                        session.termination_reason = "completed"
                        break
                    refusals += 1
                    continue
                refusals = 0
                tool = self._owner[action]
                res = tool.handle(action, data, Context(self._store, self._dir, turn, self._print))
                latest, feedback = self._record(turn, tool, action, data, res)
        else:
            session.termination_reason = "max_turns"

    # ------------------------------------------------------------------
    def _gate(self, action: str, data: dict) -> Optional[str]:
        """The reason an action is refused before it runs, or None."""
        if not action:
            return ('Your reply has no "action", so nothing was run. Send the same reply again with the '
                    f'action added, for example: {self._template()}')
        if action != "complete" and action not in self._owner:
            return (f"Unknown action '{action}'. Valid actions: {', '.join(sorted(self._owner))}, complete. "
                    f"For example: {self._template()}")
        if action != "complete" and self._stopped:
            return f"{action} refused: the study was stopped ({self._stopped}). Finish with complete."
        if self._has_result:
            check = str(data.get("check") or "").strip()
            decision = str(data.get("decision") or "").strip().lower()
            if not check:
                return (f'{action} refused: "check" is missing, so nothing was run. Send the same {action} '
                        'reply again with "check" (what the latest result shows, and whether it passed) and '
                        f'"decision" added, for example: {self._template(action)}')
            if decision not in _DECISIONS:
                return (f'{action} refused: "decision" must be "proceed" or "stop", not '
                        f'{decision or "missing"!r}. For example: {self._template(action)}')
            if action != "complete" and decision == "stop":
                return f'{action} refused: your decision is "stop"; finish with complete instead.'
            last = self._session.checks[-1] if self._session.checks else None
            if action != "complete" and last is not None and not last[1] and not self._continue_on_fail:
                return (f"{action} refused: the last check FAILED ({last[0]}). The goal does not ask to continue "
                        "after a failure: set \"decision\": \"stop\" and finish with complete, reporting the "
                        "failing buses.")
        return None

    def _template(self, action: Optional[str] = None) -> str:
        """A reply skeleton for *action* (or the action the session most likely needs next)."""
        if action is None and "wait" in getattr(self, "_owner", {}):
            action = "wait" if self._has_result else "hil_start"
        if action is None:
            pend = self._pending()
            if any("HIL" in p for p in pend):
                action = "hil_step"
            elif "exago_solve" in self._owner:
                action = "exago_solve"
            else:
                action = next((a for a in self._owner if a.endswith("_run")), "complete")
        extra = {"exago_solve": ', "start_from": "latest", "commands": [...]',
                 "hil_step": ', "start_from": "latest"',
                 "close_tie": ', "tie": [<bus>, <bus>]',
                 "gridkit_fault_screen": ', "start_from": "latest", ...fault_screen fields...',
                 **{a: ', "studies": [{"label": "...", "tmax_s": ..., "events": [...]}]'
                    for a in getattr(self, "_owner", {}) if a.endswith("_run")},
                 "complete": ', "summary": "<the OVERALL VERDICT line>", "details": "..."'}.get(action, "")
        check = ', "check": "<what the latest result shows>", "decision": "proceed"' if self._has_result else ""
        return f'{{"action": "{action}"{check}{extra}, "reasoning": "<why>"}}'

    def _objectives(self, session: RouterSession) -> bool:
        """Extract the goal's objectives (for "best"). False if the LLM cannot be reached."""
        sys_p, user_p = build_objective_extraction_prompt(self._goal, list(METRICS))
        (self._dir / "objectives_system_prompt.txt").write_text(sys_p)
        try:
            resp = self._call("objective_extraction", 0, sys_p, user_p, "objectives_system_prompt.txt")
        except LLMCallFailed as exc:
            self._llm_failed(session, 0, exc)
            return False
        parsed = parse_objective_extraction(resp.raw_text or "") or []
        for o in parsed:
            self._store.objectives.append(Objective(str(o.get("name", "")), str(o.get("direction", "")),
                                                    o.get("threshold"), str(o.get("priority") or "primary")))
        session.objectives = [vars(o) for o in self._store.objectives]
        text = ("; ".join(f"{o.direction} {o.name}" + (f" (limit {o.threshold})" if o.threshold is not None else "")
                          for o in self._store.objectives) or "none (\"best\" is not available; use \"latest\")")
        self._add(0, "objectives", "objectives from the goal", result_text=text)
        self._print(f"[Session] Objectives: {text}")
        return True

    def _record(self, turn: int, tool: ToolAdapter, action: str, data: dict,
                res: ActionResult) -> tuple[Optional[str], Optional[str]]:
        if res.feedback:
            self._add(turn, "error", res.feedback, request=data, tool=tool.name)
            self._print(f"[Turn {turn}] {res.feedback}")
            return None, res.feedback
        self._has_result = True
        self._attention = list(res.attention)
        if res.stop:
            self._stopped = res.stop
        if res.passed is not None:
            self._session.checks.append((res.verdict or action, res.passed))
        if res.row:
            self._session.rows.append({"turn": turn, **res.row})
        self._add(turn, action, res.verdict or "", request=data, tool=tool.name, verdict=res.verdict,
                  result_text=res.text, attention=res.attention, **res.record)
        if data.get("check"):
            self._print(f"[Turn {turn}] Agent check: {data.get('check')} -> {data.get('decision')}")
        if res.verdict:
            self._print(f"[Turn {turn}] {res.verdict}")
        return res.text, None

    # ------------------------------------------------------------------ prompts
    def _pending(self) -> list[str]:
        return [p for t in self._tools if (p := t.pending(self._store))]

    def _overall(self) -> str:
        if self._watch:
            return " ".join(t.overall() for t in self._tools if hasattr(t, "overall"))
        checks = self._session.checks
        tail = []
        if self._stopped:
            tail.append(f"study stopped: {self._stopped}")
        tail += self._pending()
        tail = ("; " + "; ".join(tail)) if tail else ""
        n_states = len(self._store.states)
        if not checks:
            runs = sum(1 for r in self._session.rows
                       if str(r.get("tool", "")).lower() not in ("exago", "hil", "gridkit"))
            ran = f", {runs} study action(s) run" if runs else ""
            return (f"OVERALL VERDICT: NO CHECKS — {n_states} steady state(s) solved{ran}, no tool compared or "
                    f"judged anything yet{tail}.")
        failed = [w for w, ok in checks if not ok]
        if failed:
            return f"OVERALL VERDICT: FAIL — {len(failed)} of {len(checks)} checks failed{tail}."
        return f"OVERALL VERDICT: PASS — all {len(checks)} checks passed ({n_states} steady states){tail}."

    def _state_text(self) -> str:
        lines: list[str] = []
        if not self._watch:
            if self._has_exago:
                best, why = self._store.best()
                lines += ["Steady states:", self._store.describe(),
                          f"Latest: {self._store.latest().name if self._store.states else 'none'}",
                          f"Best: {best.name + ' (' + why + ')' if best else 'not available (' + why + ')'}"]
            else:
                lines.append("No ExaGO in this session: every tool starts from its own case.")
            last = self._session.checks[-1] if self._session.checks else None
            if last is not None:
                lines.append(f"Last check: {'PASS' if last[1] else 'FAIL'} — {last[0]}")
                if not last[1] and self._has_exago:
                    lines.append("Continue after a failure: " + ("yes, the goal asks for it" if self._continue_on_fail
                                                                 else "no (the goal does not ask for it)"))
            if self._has_exago and self._attention:
                lines.append("Near the limit in the latest result: " + "; ".join(self._attention))
        # The same for every session: stopped, work not done yet, the overall line.
        if self._stopped:
            lines.append(f"The study was stopped: {self._stopped}. Finish with complete.")
        pend = self._pending()
        if pend:
            lines.append("Not done yet: " + "; ".join(pend))
        lines.append(self._overall())
        return "\n".join(lines)

    def _user_prompt(self, latest: Optional[str], feedback: Optional[str], turn: int) -> str:
        parts = [f"GOAL: {self._goal}", "", "STATE", self._state_text(), "", "HISTORY", self._digest() or "(none)"]
        if self._replacements:
            parts[2:2] = ["REPLACEMENTS (say so in your final answer)", self._replacement_text(), ""]
        if latest:
            parts += ["", "LATEST RESULT", latest]
        if feedback:
            parts += ["", "ERROR IN YOUR LAST REPLY", feedback]
        fields = '"action"' + (', "check", "decision"' if self._has_result else "") + \
            ', "reasoning" and the action\'s own fields'
        parts += ["", f"Turn {turn} of {self._max_turns}. Reply with ONE JSON object containing {fields}. "
                      f"Actions: {', '.join(sorted(self._owner))}, complete."]
        if self._has_result:
            parts.append(f"Shape of the reply (any action): {self._template()}")
        return "\n".join(parts)

    def _digest(self) -> str:
        out = []
        for e in self._entries:
            if e["turn"] > 0 and e.get("verdict"):
                req = e.get("request") or {}
                line = f"[Turn {e['turn']}] {e['action']}: {e['verdict']}"
                if req.get("check"):
                    line += f"\n    your check before it: {req['check']} -> {req.get('decision')}"
                out.append(line)
        return "\n".join(out)

    def _complete(self, turn: int, data: dict) -> tuple[bool, Optional[str]]:
        block = [] if self._stopped else [b for t in self._tools
                                           if hasattr(t, "blocks_complete") and (b := t.blocks_complete())]
        if block:
            msg = "complete refused: " + "; ".join(block) + ". Reply with wait or close_tie."
            self._add(turn, "error", msg, request=data)
            return False, msg
        pend = [] if self._stopped else self._pending()
        if pend and not self._complete_refused:
            self._complete_refused = True
            msg = ("complete refused: " + "; ".join(pend) + ". Do it first (complete is accepted after it, "
                   "or if you send complete again).")
            self._add(turn, "error", msg, request=data)
            return False, msg
        answer = {k: data.get(k, "") for k in ("check", "decision", "summary", "details", "reasoning")}
        self._session.final_answer = answer
        self._add(turn, "complete", "final answer", request=data, verdict=str(answer["summary"]), findings=answer)
        return True, None

    def _select(self, session: RouterSession) -> Optional[list[ToolAdapter]]:
        """Turn 0: the LLM chooses the tools and cases (or cannot_run). None: the session stops."""
        sys_p, user_p = build_selection_prompt(self._goal, self._offers)
        (self._dir / "selection_system_prompt.txt").write_text(sys_p)
        self._print("[Selection] Choosing the tools for the goal...")
        feedback = None
        for _ in range(_MAX_SELECTION_TRIES):
            prompt = user_p + (f"\n\nERROR IN YOUR LAST REPLY\n{feedback}" if feedback else "")
            try:
                resp = self._call("tool_selection", 0, sys_p, prompt, "selection_system_prompt.txt")
            except LLMCallFailed as exc:
                self._llm_failed(session, 0, exc)
                return None
            data = resp.json_data
            if data is None:
                feedback = "Your reply was not a valid JSON object. Reply with exactly one JSON object."
                self._add(0, "error", "selection reply was not JSON", result_text=(resp.raw_text or "")[:2000])
                continue
            sel, feedback = check_selection(data, self._offers, self._goal)
            if sel is None:
                self._add(0, "error", feedback, request=data)
                self._print(f"[Selection] {feedback}")
                continue
            session.selection = sel.to_dict()
            self._add(0, "selection", "tools chosen" if not sel.cannot_run else "cannot run",
                      request=data, result_text=sel.text())
            for line in sel.text().splitlines():
                self._print(f"[Selection] {line}")
            if sel.cannot_run:
                session.termination_reason = "no_capable_tool"
                session.overall_verdict = (f"OVERALL VERDICT: NOT RUN — no available tool can do what the goal needs: "
                                           f"{sel.cannot_run['missing']}. {sel.cannot_run['reason']}")
                return None
            self._replacements = sel.replacements
            self._selected_mode = sel.mode
            return self._factory(sel)
        session.termination_reason = "selection_failed"
        session.error = feedback
        session.overall_verdict = f"OVERALL VERDICT: NOT RUN — the tools could not be chosen: {feedback}"
        return None

    def _replacement_text(self) -> str:
        return "; ".join(f"{r['asked']} was asked for but is not available, {r['used']} is used instead"
                         + (f" ({r['why']})" if r.get("why") else "") for r in self._replacements)

    def _llm_failed(self, session: RouterSession, turn: int, exc: LLMCallFailed) -> None:
        """A terminal LLM API error: the session ends as api_error / quota_exhausted."""
        session.termination_reason = exc.termination
        session.error = exc.message
        self._add(turn, "error", f"LLM call failed ({exc.termination})", result_text=exc.message)
        msg = f"[LLM] Session ended: {exc.termination} after {exc.attempts} attempt(s): {exc.message[:300]}"
        print(msg, flush=True)                  # always, also with --quiet
        logger.warning(msg)

    def _tool_records(self) -> tuple[dict, list[dict]]:
        """Each started tool's settings, and its input files with SHA-256 (never raises)."""
        settings, files = {}, []
        for t in self._tools:
            try:
                settings[t.name] = {"title": t.title, **t.settings()}
            except Exception as exc:              # noqa: BLE001 - the journal must still be written
                settings[t.name] = {"title": t.title, "error": f"{type(exc).__name__}: {exc}"}
            try:
                files += [{"tool": t.name, **r} for r in file_records(t.input_files())]
            except Exception as exc:              # noqa: BLE001
                files.append({"tool": t.name, "error": f"{type(exc).__name__}: {exc}"})
        return settings, files

    # ------------------------------------------------------------------ analysis
    def _analysis(self, session: RouterSession) -> None:
        """One LLM call after the session: an engineering analysis of everything that ran."""
        if session.termination_reason in ("not_run", "no_capable_tool", "selection_failed", "") \
                or session.termination_reason in EXIT_CODES:
            return
        if not self._mode or (not self._store.states and not self._session.rows):
            return
        material = self._analysis_material(session)
        sys_p, user_p = build_analysis_prompt(self._goal, material, mode=self._mode)
        (self._dir / "analysis_system_prompt.txt").write_text(sys_p)
        self._print("[Session] Writing the final analysis...")
        try:
            resp = self._call("analysis", 0, sys_p, user_p, "analysis_system_prompt.txt")
        except LLMCallFailed as exc:
            session.analysis = f"(final analysis not written: {exc.termination} after {exc.attempts} attempt(s): {exc.message[:300]})"
            return
        text = (resp.raw_text or "").strip()
        session.analysis = text
        session.analysis_path = self._dir / "analysis.txt"
        session.analysis_path.write_text(text + "\n", encoding="utf-8")

    def _analysis_material(self, session: RouterSession) -> str:
        parts = ["STEADY STATES (made by ExaGO; metrics from the solved files)"] if self._store.states else []
        for s in self._store.states:
            m = s.metrics
            parts.append(f"{s.name}: {s.label}; built on {('S' + str(s.parent)) if s.parent is not None else 'the input case'}; "
                         f"commands {json.dumps(s.commands)}; " + ", ".join(f"{k} {v:.6g}" for k, v in m.items()))
        if self._replacements:
            parts += ["", "REPLACEMENTS", self._replacement_text()]
        parts += ["", "EVERY ACTION, IN ORDER (with the agent's check and decision, and the full result)"]
        for e in self._entries:
            if e["turn"] == 0 or e["action"] == "complete":
                continue
            req = e.get("request") or {}
            head = f"--- Turn {e['turn']}: {e['action']}" + (f" ({e.get('tool')})" if e.get("tool") else "")
            parts.append(head)
            if req.get("check"):
                parts.append(f"Agent check: {req['check']} -> {req.get('decision')}")
            if e["action"] == "error":
                parts.append(f"Refused: {e['description']}")
            elif e.get("result_text"):
                parts.append(str(e["result_text"]))
        events = self._dir / "events.csv"
        if self._watch and events.exists():
            parts += ["", "SCENARIO AND SWITCHING EVENTS (time after the start; the agent was not shown the "
                          "scenario events)", events.read_text().strip()]
        parts += ["", f"{self._overall()}", f"Session ended: {session.termination_reason}"]
        if session.final_answer:
            parts += ["", "THE AGENT'S FINAL ANSWER", json.dumps(session.final_answer, indent=1)]
        return "\n".join(parts)

    # ------------------------------------------------------------------ records
    def _write_log(self, text: str) -> None:
        with self._log.open("a", encoding="utf-8") as f:
            f.write(text.rstrip("\n") + "\n")

    def _add(self, turn: int, action: str, description: str = "", **fields) -> None:
        entry = {"turn": turn, "action": action, "description": description,
                 "timestamp": datetime.now().isoformat(timespec="seconds"), **fields}
        self._entries.append(entry)
        req = fields.get("request") or {}
        parts = [f"\n=== Turn {turn}: {action}" + (f" ({fields['tool']})" if fields.get("tool") else "")
                 + (f" - {description}" if description else "")]
        if req.get("check"):
            parts.append(f"Agent check: {req['check']}")
            parts.append(f"Agent decision: {req.get('decision')}")
        if req.get("reasoning"):
            parts.append(f"LLM reasoning: {req['reasoning']}")
        if req:
            parts.append("LLM action: " + json.dumps({k: v for k, v in req.items()
                                                      if k not in ("reasoning", "check", "decision")}))
        if fields.get("result_text"):
            parts.append("Result:\n" + str(fields["result_text"]))
        if fields.get("findings"):
            f = fields["findings"]
            parts.append(f"Final summary: {f.get('summary', '')}\nFinal details:\n{f.get('details', '')}")
        self._write_log("\n".join(parts))

    def _summary_table(self) -> str:
        s = self._session
        lines = [f"Goal: {s.goal}", f"Tools: {', '.join(s.tools) or 'none'}",
                 "Objectives: " + ("; ".join(f"{o['direction']} {o['name']}" for o in s.objectives) or "none"), "",
                 f"{'Turn':>4} | {'Tool':<7} | {'State':<5} | {'What':<40} | Result", "-" * 110]
        for r in s.rows:
            lines.append(f"{r['turn']:>4} | {r['tool']:<7} | {r.get('state', ''):<5} | "
                         f"{str(r.get('what', ''))[:40]:<40} | {r.get('result', '')}")
        lines += ["", s.overall_verdict, f"Stopped: {s.termination_reason}"]
        return "\n".join(lines)

    @log_scope(logger, "Router finalization")
    def _finalize(self, session: RouterSession) -> RouterSession:
        if not session.overall_verdict:
            session.overall_verdict = self._overall()
        tool_settings, input_files = self._tool_records()
        journal = {"tool": "router", "goal": session.goal, "session_dir": str(self._dir), "tools": session.tools,
                   "llm": {"backend": self._cfg.llm.backend, "model": self._cfg.llm.model},
                   "llm_settings": self._llm_settings, "llm_events": self._llm_events,
                   "router_settings": {"max_turns": self._max_turns, "continue_on_fail": self._continue_on_fail},
                   "tool_settings": tool_settings, "input_files": input_files,
                   "selection": session.selection,
                   "mode": session.mode,
                   "tool_catalog": [{"tool": o.key, "kind": o.group, "available": o.available,
                                     "reasons": o.reasons, "cases": len(o.cases)} for o in self._offers or []],
                   "objectives": session.objectives,
                   "steady_states": [{"name": s.name, "label": s.label, "tool": s.tool, "application": s.application,
                                      "parent": s.parent, "commands": s.commands, "network": str(s.network_file),
                                      "solved": str(s.solved_file), "metrics": s.metrics}
                                     for s in self._store.states],
                   "termination_reason": session.termination_reason, "error": session.error,
                   "overall_verdict": session.overall_verdict, "summary_rows": session.rows,
                   "final_answer": session.final_answer, "analysis": session.analysis,
                   "entries": self._entries, "token_usage": session.token_ledger.to_dict()}
        session.journal_path = self._dir / "journal.json"
        session.journal_path.write_text(json.dumps(journal, indent=1, default=str), encoding="utf-8")
        session.summary_path = self._dir / "summary.txt"
        session.summary_path.write_text(self._summary_table() + "\n", encoding="utf-8")
        self._write_log(f"\n=== End of session\n{session.overall_verdict}\nStopped: {session.termination_reason}"
                        + (f"\nError: {session.error}" if session.error else "")
                        + f"\n{session.token_ledger.summary_text()}")
        if session.analysis:
            self._write_log(f"\n=== Final analysis\n{session.analysis}")
        print()
        print("=" * 60)
        print("  AgentiGrid router session complete")
        print("=" * 60)
        print(f"  Goal:       {session.goal}")
        print(f"  Tools:      {', '.join(session.tools) or 'none'}")
        if self._replacements:
            print(f"  Replaced:   {self._replacement_text()}")
        print(f"  Stopped:    {session.termination_reason}")
        if session.error:
            print(f"  Error:      {session.error[:300]}")
        print(f"  {session.overall_verdict}")
        if session.final_answer:
            print(f"  Summary:    {session.final_answer.get('summary', '')}")
        print(f"  {session.token_ledger.summary_text()}")
        print(f"  Log:        {self._log}")
        if session.analysis_path:
            print(f"  Analysis:   {session.analysis_path}")
        print(f"  Transcript: {self._transcript}")
        print(f"  Summary:    {session.summary_path}")
        print(f"  Journal:    {session.journal_path}")
        return session
