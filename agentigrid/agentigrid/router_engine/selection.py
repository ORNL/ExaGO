"""Turn 0 of a router session: the LLM picks the tools and their cases from the goal.

The user gives only the goal (``agentigrid --tool router "<goal>"``). Before the study
starts, the LLM is shown every backend AgentiGrid knows (registry.py), whether it is
available on this machine, what it can do, and the cases it may use. It replies with
one of:

* ``select_tools``: the tools and one case each, plus any replacement (a tool the goal
  asks for that is not available, replaced by an available tool of the same kind), and
  the session's ``mode`` (one of the exact names in prompts/router MODES: Is_steady,
  Is_transient, Is_steady+Is_transient, Is_chained, Is_chained+Is_transient). The code
  checks the mode against the tools chosen (``mode_of``) and builds the session's
  system prompt from it;
* ``cannot_run``: no available tool can do what the goal needs; the session stops.

Cases: a case the goal names (a path, or a ParaEMT case name) is used; otherwise the
LLM picks from the cases in the ``cases_dir`` the user set for that tool in the config
(ParaEMT: its shipped cases). Nothing is searched for outside those folders.

The code holds the rules: a chosen tool must be available, its case must exist, a
replacement must be of the same kind (group) as the tool it replaces, tools that work
from ExaGO steady states need ExaGO, a tool the goal names that is not available
must be replaced or reported with cannot_run, and the mode must match the tools.

Starting state, checked by the code before the first LLM call: a tool that starts from
its own case (OWN_STATE) needs a case with a starting state (``starting_state``). Such a
tool cannot take an ExaGO steady state in the router, so a case without one is not
offered, and is refused when the goal names it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from agentigrid.config import AppConfig
from agentigrid.prompts.router.system_prompt import CHAINED, MODES, STEADY, TRANSIENT
from agentigrid.router_engine import registry

# Kind of simulation: a replacement must be of the same group.
GROUPS = {"exago": "steady state", "gridkit_phasor": "phasor dynamics", "gridkit_emt": "EMT",
          "paraemt": "EMT", "dpsim": "EMT", "typhoon_hil": "real-time HIL"}
# Tools that start from ExaGO steady states (not standalone): the handoff (Is_chained).
NEEDS_EXAGO = ("gridkit_phasor", "typhoon_hil")
# Tools that start from their own case's operating point (Is_transient).
OWN_STATE = ("gridkit_emt", "paraemt", "dpsim")
# Words in a goal that name one tool (to find tools the goal asks for by name).
NAMED_BY = {"exago": (r"\bExaGO\b",), "gridkit_phasor": (r"\bGridKit phasor\b", r"\bDynamicSimulation\b"),
            "gridkit_emt": (r"\bGridKit EMT\b", r"\bTransientSimulation\b"), "paraemt": (r"\bParaEMT\b",),
            "typhoon_hil": (r"\bTyphoon\b", r"\bHIL\b"), "dpsim": (r"\bDPsim\b",)}
# Event types of the router's tools, in the shared EMT format where there is one.
TOOL_EVENTS = {"exago": "none (steady state: line/generator status, loads and set points in the solve)",
               "gridkit_phasor": "bus fault to ground (fault screens), from an ExaGO steady state",
               "gridkit_emt": "switch (open/close a Switch device of the case); no fault, trip or step",
               "paraemt": "bus_fault, line_trip (with a bus_fault), gen_trip, gov_step, exc_step",
               "typhoon_hil": "tie switch close (switching study, compared with ExaGO)",
               "dpsim": "none (structure only)"}
# What the router's tool does, where it is less than the backend can do with its own --tool.
ROUTER_STUDIES = {"exago": ("AC power flow (PFLOW)", "AC optimal power flow (OPFLOW)")}
CASE_KIND = {"exago": ("MATPOWER .m file", ("*.m",)), "gridkit_phasor": ("GridKit .case.json", ("*.case.json",)),
             "gridkit_emt": ("GridKit EMT study .solver.json", ("*.solver.json",)),
             "paraemt": ("shipped ParaEMT case name", ()), "typhoon_hil": ("Typhoon schematic .tse", ("*.tse",)),
             "dpsim": ("folder of CIM .xml files", ())}
CASES_KEY = {"exago": "exago.cases_dir", "gridkit_phasor": "gridkit.cases_dir",
             "gridkit_emt": "gridkit_emt.cases_dir", "paraemt": "paraemt.main_dir (shipped cases)",
             "typhoon_hil": "hil.cases_dir", "dpsim": "dpsim.cases_dir"}
MAX_CASES = 100


@dataclass
class Offer:
    """One backend as the LLM sees it at turn 0."""
    key: str
    name: str
    group: str
    available: bool
    reasons: list[str]
    studies: tuple[str, ...]
    events: str
    cases: dict[str, str] = field(default_factory=dict)      # name shown -> path (ParaEMT: name)
    no_state: dict[str, str] = field(default_factory=dict)   # case without a starting state -> why

    def text(self) -> str:
        head = f"- {self.key} ({self.name}), kind: {self.group}: " + \
            ("AVAILABLE" if self.available else "NOT AVAILABLE (" + "; ".join(self.reasons[:3]) + ")")
        if not self.available:
            return head
        lines = [head, f"    does: {'; '.join(self.studies)}", f"    events: {self.events}"]
        if self.key in NEEDS_EXAGO:
            lines.append("    starts from ExaGO steady states: select exago too")
        if self.key in OWN_STATE:
            lines.append("    starts from its own case's operating point (takes no ExaGO steady state)")
        kind = CASE_KIND[self.key][0]
        if self.cases:
            names = list(self.cases)
            more = f" (+{len(names) - MAX_CASES} more)" if len(names) > MAX_CASES else ""
            lines.append(f"    cases ({kind}): {', '.join(names[:MAX_CASES])}{more}")
        else:
            lines.append(f"    cases: none listed ({CASES_KEY[self.key]} not set): the goal must give a "
                         f"{kind} path")
        if self.no_state:
            names = list(self.no_state)
            more = f" (+{len(names) - MAX_CASES} more)" if len(names) > MAX_CASES else ""
            lines.append(f"    not usable, no starting state: {', '.join(names[:MAX_CASES])}{more}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Cases each tool may use
# ---------------------------------------------------------------------------

def _cases_dir(key: str, cfg: AppConfig) -> Optional[Path]:
    return {"exago": cfg.exago.cases_dir, "gridkit_phasor": cfg.gridkit.cases_dir,
            "gridkit_emt": cfg.gridkit_emt.cases_dir, "typhoon_hil": cfg.hil.cases_dir,
            "dpsim": cfg.dpsim.cases_dir}.get(key)


def list_cases(key: str, cfg: AppConfig) -> dict[str, str]:
    """The cases of *key* the LLM may pick: name -> path (ParaEMT: name -> name)."""
    if key == "paraemt":
        from agentigrid.paraemt_parsers.case import CASES
        main = cfg.paraemt.main_dir
        return {n: n for n, (pfd, _) in CASES.items() if main is not None and (Path(main) / "cases" / pfd).exists()}
    out: dict[str, str] = {}
    if key == "typhoon_hil" and cfg.hil.model is not None and Path(cfg.hil.model).exists():
        out[Path(cfg.hil.model).name] = str(cfg.hil.model)
    root = _cases_dir(key, cfg)
    if root is None or not Path(root).is_dir():
        return out
    root = Path(root)
    if key == "dpsim":
        dirs = [root] + sorted(p for p in root.rglob("*") if p.is_dir())
        for d in dirs:
            if any(d.glob("*.xml")):
                out[str(d.relative_to(root)) if d != root else root.name] = str(d)
        return out
    for pattern in CASE_KIND[key][1]:
        for p in sorted(root.rglob(pattern)):
            if p.is_file():
                out.setdefault(str(p.relative_to(root)), str(p))
    return out


def starting_state(key: str, case: str) -> Optional[str]:
    """None if the case of *key* has a starting state (or *key* takes an ExaGO steady
    state), else why not. Read from the case files, before any LLM call.

    * gridkit_emt: the study file must name a state_file that exists.
    * paraemt: its power flow file (cases/pfd_*.json) is a solved power flow; list_cases
      offers only cases whose file exists.
    * dpsim: not checked (structure only).
    """
    if key != "gridkit_emt":
        return None
    p = Path(case)
    try:
        study = json.loads(p.read_text())
    except (OSError, ValueError) as exc:
        return f"study file not readable: {exc}"
    state = study.get("state_file") if isinstance(study, dict) else None
    if not state:
        return "the study file names no state_file"
    path = Path(state) if Path(state).is_absolute() else p.parent / state
    if not path.exists():
        return f"state file not found: {path}"
    return None


def catalog(cfg: AppConfig, statuses: Optional[list] = None) -> list[Offer]:
    """Every backend with its availability (a scan of the configured paths) and cases;
    cases without a starting state are set apart (``Offer.no_state``)."""
    statuses = statuses if statuses is not None else registry.scan(cfg)
    offers = []
    for st in statuses:
        b = registry.get(st.key)
        cases, no_state = {}, {}
        for name, path in (list_cases(st.key, cfg) if st.available else {}).items():
            why = starting_state(st.key, path)
            if why:
                no_state[name] = why
            else:
                cases[name] = path
        offers.append(Offer(st.key, b.name, GROUPS.get(st.key, b.domain), st.available, st.reasons(),
                            ROUTER_STUDIES.get(st.key, b.studies), TOOL_EVENTS.get(st.key, ", ".join(b.events) or "none"),
                            cases, no_state))
    return offers


# ---------------------------------------------------------------------------
# The session's mode
# ---------------------------------------------------------------------------

def mode_from(has_exago: bool, chained: bool, transient: bool) -> str:
    """The mode of a session with ExaGO / a tool that takes ExaGO steady states / a tool
    that starts from its own case (one of prompts/router MODES, not Is_HIL)."""
    if chained:
        return f"{CHAINED}+{TRANSIENT}" if transient else CHAINED
    if has_exago:
        return f"{STEADY}+{TRANSIENT}" if transient else STEADY
    return TRANSIENT


def mode_of(keys) -> str:
    """The mode the chosen backend keys make."""
    keys = set(keys)
    return mode_from("exago" in keys, bool(keys & set(NEEDS_EXAGO)), bool(keys & set(OWN_STATE)))


# ---------------------------------------------------------------------------
# The prompt
# ---------------------------------------------------------------------------

SYSTEM = """\
You choose the simulation tools for a power-system study. You are given the goal and the
tools AgentiGrid knows, with what each can do and whether it is available on this machine.
Reply with ONE JSON object and nothing else, in one of two forms.

1. The goal can be done (in full, or with a replacement):
{"action": "select_tools",
 "tools": [{"tool": "<key>", "case": "<case>", "purpose": "<what this tool does for the goal>"}],
 "replacements": [{"asked": "<key the goal asks for>", "used": "<key used instead>", "why": "<reason>"}],
 "mode": "<one of the five mode names below, written exactly>",
 "reasoning": "<why these tools>"}

2. No available tool can do what the goal needs:
{"action": "cannot_run", "missing": "<the capability or tool that is missing>",
 "reason": "<why no available tool can do it>"}

Rules:
- Choose only AVAILABLE tools, one case each, and only the tools the goal needs.
- Case: if the goal names a case (a file path, a case name, or a ParaEMT case such as 240),
  use it. Otherwise choose one from the tool's listed cases (write it as listed).
- If the goal asks for a tool that is NOT AVAILABLE, replace it with an AVAILABLE tool of the
  same kind (EMT for EMT, steady state for steady state, ...) and list it in "replacements".
  The replacement must not be a tool the goal already uses for its own part (a comparison of a
  tool with itself is no comparison).
- If no available tool of the needed kind exists, or no available tool has the event or study
  the goal needs, reply cannot_run. Never pick a tool of another kind as a stand-in (a phasor
  simulation is not an EMT simulation).
- Tools that start from ExaGO steady states need exago in the same selection.
- A tool that starts from its own case's operating point needs a case with a starting
  state: choose only from its listed cases (never one listed as "not usable").

Mode (the kind of session; write the name exactly):
- "Is_steady": exago only.
- "Is_transient": only tools that start from their own case's operating point.
- "Is_steady+Is_transient": exago and such tools, with no handoff between them.
- "Is_chained": an ExaGO steady state is the starting point of another tool (a tool that
  starts from ExaGO steady states).
- "Is_chained+Is_transient": a handoff as in Is_chained, and tools that start from their
  own case besides.
"""


def build_selection_prompt(goal: str, offers: list[Offer]) -> tuple[str, str]:
    user = "\n".join(["GOAL: " + goal, "", "TOOLS", *(o.text() for o in offers), "",
                      'Reply with ONE JSON object: "select_tools" or "cannot_run".'])
    return SYSTEM, user


# ---------------------------------------------------------------------------
# Checking the LLM's choice
# ---------------------------------------------------------------------------

@dataclass
class Choice:
    key: str
    case: str                 # path (ParaEMT: case name)
    purpose: str = ""


@dataclass
class Selection:
    choices: list[Choice] = field(default_factory=list)
    replacements: list[dict] = field(default_factory=list)
    cannot_run: Optional[dict] = None             # {"missing", "reason"}
    reasoning: str = ""
    mode: str = ""                                # one of prompts/router MODES

    def to_dict(self) -> dict:
        return {"tools": [vars(c) for c in self.choices], "replacements": self.replacements,
                "mode": self.mode, "cannot_run": self.cannot_run, "reasoning": self.reasoning}

    def text(self) -> str:
        if self.cannot_run:
            return f"cannot run: {self.cannot_run.get('missing')} - {self.cannot_run.get('reason')}"
        lines = [f"{c.key}: {c.case}" + (f" ({c.purpose})" if c.purpose else "") for c in self.choices]
        lines += [f"replacement: {r['asked']} asked, {r['used']} used ({r.get('why', '')})"
                  for r in self.replacements]
        lines += [f"mode: {self.mode}"] if self.mode else []
        return "\n".join(lines)


def named_in_goal(goal: str) -> list[str]:
    """Backend keys the goal names (ExaGO, ParaEMT, DPsim, Typhoon/HIL, GridKit EMT/phasor)."""
    return [k for k, pats in NAMED_BY.items() if any(re.search(p, goal, re.IGNORECASE) for p in pats)]


def _key(value, by_key: dict[str, Offer]) -> Optional[str]:
    v = str(value or "").strip().lower()
    if v in by_key:
        return v
    for k, o in by_key.items():
        if v == o.name.lower():
            return k
    return None


def _resolve_case(offer: Offer, case: str) -> tuple[Optional[str], Optional[str]]:
    """(path or ParaEMT name, None) or (None, why not)."""
    case = str(case or "").strip()
    if not case:
        return None, f"{offer.key}: no case given"
    if offer.key == "paraemt":
        name = Path(case).name.removeprefix("pfd_").split("_")[0] if case.startswith("pfd_") else case
        if name in offer.cases:
            return name, None
        return None, f"paraemt: no shipped case {case!r} (cases: {', '.join(offer.cases) or 'none'})"
    if case in offer.no_state:
        return None, (f"{offer.key}: case {case!r} has no starting state ({offer.no_state[case]}); "
                      "choose a listed case, or reply cannot_run")
    if case in offer.cases:
        return offer.cases[case], None
    by_base = [p for n, p in offer.cases.items() if Path(n).name == case or Path(n).stem == case
               or Path(n).name.split(".")[0] == case]
    if len(by_base) == 1:
        return by_base[0], None
    if len(by_base) > 1:
        return None, f"{offer.key}: case {case!r} is ambiguous: {', '.join(by_base[:5])}"
    p = Path(case).expanduser()
    if p.exists():
        kind, patterns = CASE_KIND[offer.key]
        ok = (p.is_dir() and any(p.glob("*.xml"))) if offer.key == "dpsim" else \
            (p.is_file() and any(p.match(pat) for pat in patterns))
        if not ok:
            return None, f"{offer.key}: {case} is not a {kind}"
        why = starting_state(offer.key, str(p))
        if why:
            return None, (f"{offer.key}: {case} has no starting state ({why}); this tool starts from its "
                          "own case, not from an ExaGO steady state: choose a case with one, or reply cannot_run")
        return str(p), None
    return None, (f"{offer.key}: case {case!r} not found; give a path that exists or one of: "
                  f"{', '.join(list(offer.cases)[:20]) or '(none listed)'}")


def check_selection(data: dict, offers: list[Offer], goal: str) -> tuple[Optional[Selection], Optional[str]]:
    """(Selection, None), or (None, feedback for the LLM)."""
    by_key = {o.key: o for o in offers}
    action = str(data.get("action", "")).lower()
    if action == "cannot_run":
        missing, reason = str(data.get("missing") or "").strip(), str(data.get("reason") or "").strip()
        if not missing or not reason:
            return None, 'cannot_run needs "missing" and "reason".'
        return Selection(cannot_run={"missing": missing, "reason": reason},
                         reasoning=str(data.get("reasoning") or "")), None
    if action != "select_tools":
        return None, f'Unknown action {action or "(none)"!r}: reply with "select_tools" or "cannot_run".'
    tools = data.get("tools")
    if not isinstance(tools, list) or not tools:
        return None, 'select_tools needs "tools": a list of {"tool", "case", "purpose"}.'
    sel = Selection(reasoning=str(data.get("reasoning") or ""))
    errors = []
    for t in tools:
        t = t if isinstance(t, dict) else {}
        key = _key(t.get("tool"), by_key)
        if key is None:
            errors.append(f"unknown tool {t.get('tool')!r} (tools: {', '.join(by_key)})")
            continue
        if not by_key[key].available:
            errors.append(f"{key} is NOT AVAILABLE: replace it with an available tool of the same kind, "
                          "or reply cannot_run")
            continue
        if any(c.key == key for c in sel.choices):
            errors.append(f"{key} chosen twice: one case per tool")
            continue
        case, why = _resolve_case(by_key[key], t.get("case"))
        if why:
            errors.append(why)
            continue
        sel.choices.append(Choice(key, case, str(t.get("purpose") or "")))
    chosen = {c.key for c in sel.choices}
    for key in chosen & set(NEEDS_EXAGO):
        if "exago" not in chosen:
            errors.append(f"{key} starts from ExaGO steady states: select exago too")
    asked_named = set(named_in_goal(goal))
    for r in data.get("replacements") or []:
        r = r if isinstance(r, dict) else {}
        asked, used = _key(r.get("asked"), by_key), _key(r.get("used"), by_key)
        if asked is None or used is None:
            errors.append(f"replacement {r}: 'asked' and 'used' must be tool keys")
            continue
        if by_key[asked].available:
            errors.append(f"replacement of {asked}: it is available, so use it")
        elif GROUPS[asked] != GROUPS[used]:
            errors.append(f"replacement of {asked} ({GROUPS[asked]}) by {used} ({GROUPS[used]}): not the same kind; "
                          "reply cannot_run if no tool of the same kind is available")
        elif used not in chosen:
            errors.append(f"replacement {used} is not in \"tools\"")
        elif used in asked_named:
            errors.append(f"{used} replaces {asked}, but the goal already uses {used} for its own part: "
                          "that would compare a tool with itself; reply cannot_run")
        else:
            sel.replacements.append({"asked": asked, "used": used, "why": str(r.get("why") or "")})
    replaced = {r["asked"] for r in sel.replacements}
    for key in sorted(asked_named):
        if not by_key[key].available and key not in replaced:
            errors.append(f"the goal names {key}, which is NOT AVAILABLE: list a replacement of the same kind, "
                          "or reply cannot_run")
    mode = str(data.get("mode") or "").strip()
    if not errors:
        expected = mode_of(chosen)
        if mode not in MODES[:-1]:
            errors.append(f"\"mode\" must be one of {', '.join(MODES[:-1])} (written exactly); "
                          f"the tools chosen make {expected}")
        elif mode != expected:
            errors.append(f"mode {mode} does not match the tools chosen (they make {expected}): "
                          "change the mode or the tools")
    if errors:
        return None, "Selection refused: " + "; ".join(errors) + "."
    sel.mode = mode
    return sel, None


# ---------------------------------------------------------------------------
# The tools of a selection
# ---------------------------------------------------------------------------

def make_adapters(cfg: AppConfig, selection: Selection, backend=None) -> list:
    """Router adapters for the chosen tools, in registry order (ExaGO first)."""
    order = [b.key for b in registry.BACKENDS]
    adapters = []
    for c in sorted(selection.choices, key=lambda c: order.index(c.key)):
        if c.key == "exago":
            from agentigrid.exago_engine.executor import SimulationExecutor
            from agentigrid.router_engine.adapters.exago import APPLICATIONS, ExagoAdapter
            executor = SimulationExecutor(cfg.exago, cfg.output)
            binaries = {}
            for app in APPLICATIONS:
                try:
                    binaries[app] = executor.resolve_binary(app)
                except FileNotFoundError:
                    pass
            adapters.append(ExagoAdapter(Path(c.case), binaries))
        elif c.key == "gridkit_phasor":
            from agentigrid.gridkit_engine.settings import GridkitSettings
            from agentigrid.router_engine.adapters.gridkit import GridkitAdapter
            adapters.append(GridkitAdapter(Path(c.case), GridkitSettings.from_config(cfg), cfg=cfg, backend=backend))
        elif c.key == "typhoon_hil":
            from agentigrid.hil_engine.settings import HilSettings
            from agentigrid.router_engine.adapters.hil import HilAdapter
            adapters.append(HilAdapter(Path(c.case), HilSettings.from_config(cfg, model=Path(c.case))))
        elif c.key == "paraemt":
            from agentigrid.paraemt_engine import ParaemtSettings
            from agentigrid.router_engine.adapters.paraemt import ParaemtAdapter
            adapters.append(ParaemtAdapter(c.case, ParaemtSettings.from_config(cfg)))
        elif c.key == "gridkit_emt":
            from agentigrid.gridkit_emt_engine import GridkitEmtSettings
            from agentigrid.router_engine.adapters.gridkit_emt import GridkitEmtAdapter
            adapters.append(GridkitEmtAdapter(Path(c.case), GridkitEmtSettings.from_config(cfg)))
        elif c.key == "dpsim":
            from agentigrid.dpsim_engine import DpsimSettings
            from agentigrid.router_engine.adapters.dpsim import DpsimAdapter
            adapters.append(DpsimAdapter(Path(c.case), DpsimSettings.from_config(cfg)))
    return adapters
