"""Turn-0 tool selection: the LLM picks tools and cases from the goal; replacements of the same
kind; cannot_run when no available tool can do it. No simulator runs (fake GridKit EMT script)."""

from __future__ import annotations

import json

import pytest

from agentigrid import cli
from agentigrid.config import load_config
from agentigrid.router_engine.adapters.gridkit_emt import GridkitEmtAdapter
from agentigrid.router_engine.agent_loop import RouterAgentLoop
from agentigrid.router_engine.selection import (
    GROUPS, Offer, build_selection_prompt, catalog, check_selection, list_cases, mode_of, named_in_goal,
    starting_state,
)

from tests.hil.test_agent_loop import ScriptedBackend
from tests.router.test_emt_tools import _gk_engine


def _offer(key, available=True, cases=None):
    return Offer(key, key, GROUPS[key], available, [] if available else ["not configured"],
                 ("x",), "events", cases if cases is not None else {})


def _offers(tmp_path, dpsim=False, gridkit_emt=True):
    study = tmp_path / "toy.solver.json"
    _study(study)
    case_m = tmp_path / "case9.m"
    case_m.write_text("")
    return [_offer("exago", cases={"case9.m": str(case_m)}),
            _offer("gridkit_phasor", cases={"IEEE39.case.json": str(tmp_path / "IEEE39.case.json")}),
            _offer("gridkit_emt", available=gridkit_emt, cases={"Toy/toy.solver.json": str(study)}),
            _offer("paraemt", cases={"9": "9", "240": "240"}),
            _offer("typhoon_hil", available=False),
            _offer("dpsim", available=dpsim)]


def _study(path, state=True):
    """A GridKit EMT study file, with (or without) a state file next to it."""
    if state:
        (path.parent / "toy.state.json").write_text("{}")
    path.write_text(json.dumps({"system_model_file": "toy.case.json", **({"state_file": "toy.state.json"}
                                                                         if state else {})}))


def _sel(tools, replacements=None, mode=None):
    """A select_tools reply; *mode* defaults to the mode the tools make."""
    return {"action": "select_tools", "tools": tools, "replacements": replacements or [],
            "mode": mode if mode is not None else mode_of(t["tool"] for t in tools), "reasoning": "r"}


# ---------------------------------------------------------------- rules
def test_available_tool_with_listed_case(tmp_path):
    sel, fb = check_selection(_sel([{"tool": "paraemt", "case": "240", "purpose": "fault"}]),
                              _offers(tmp_path), "fault at bus 4005 in ParaEMT")
    assert fb is None and [(c.key, c.case) for c in sel.choices] == [("paraemt", "240")]


def test_case_by_short_name_and_by_path(tmp_path):
    offers = _offers(tmp_path)
    sel, fb = check_selection(_sel([{"tool": "gridkit_emt", "case": "toy"}]), offers, "g")
    assert fb is None and sel.choices[0].case == str(tmp_path / "toy.solver.json")
    other = tmp_path / "elsewhere" / "big.solver.json"
    other.parent.mkdir()
    _study(other)
    sel, fb = check_selection(_sel([{"tool": "gridkit_emt", "case": str(other)}]), offers, f"use {other}")
    assert fb is None and sel.choices[0].case == str(other)


def test_case_not_found_or_wrong_type(tmp_path):
    offers = _offers(tmp_path)
    _, fb = check_selection(_sel([{"tool": "paraemt", "case": "118"}]), offers, "g")
    assert "no shipped case '118'" in fb
    _, fb = check_selection(_sel([{"tool": "exago", "case": str(tmp_path / "toy.solver.json")}]), offers, "g")
    assert "is not a MATPOWER .m file" in fb


def test_unavailable_tool_is_refused(tmp_path):
    _, fb = check_selection(_sel([{"tool": "dpsim", "case": "x"}]), _offers(tmp_path), "g")
    assert "dpsim is NOT AVAILABLE" in fb


def test_replacement_of_same_kind_is_accepted(tmp_path):
    sel, fb = check_selection(
        _sel([{"tool": "paraemt", "case": "9"}], [{"asked": "dpsim", "used": "paraemt", "why": "both EMT"}]),
        _offers(tmp_path), "Apply a fault at bus 5 in DPsim")
    assert fb is None and sel.replacements == [{"asked": "dpsim", "used": "paraemt", "why": "both EMT"}]


def test_replacement_of_other_kind_is_refused(tmp_path):
    _, fb = check_selection(
        _sel([{"tool": "exago", "case": "case9.m"}, {"tool": "gridkit_phasor", "case": "IEEE39.case.json"}],
             [{"asked": "dpsim", "used": "gridkit_phasor"}]),
        _offers(tmp_path), "fault in DPsim")
    assert "not the same kind" in fb


def test_replacement_that_compares_a_tool_with_itself_is_refused(tmp_path):
    _, fb = check_selection(
        _sel([{"tool": "paraemt", "case": "9"}], [{"asked": "dpsim", "used": "paraemt"}]),
        _offers(tmp_path), "Compare ParaEMT and DPsim for a fault at bus 5")
    assert "compare a tool with itself" in fb


def test_named_unavailable_tool_needs_replacement_or_cannot_run(tmp_path):
    _, fb = check_selection(_sel([{"tool": "paraemt", "case": "9"}]), _offers(tmp_path), "run it in DPsim")
    assert "the goal names dpsim, which is NOT AVAILABLE" in fb


def test_replacing_an_available_tool_is_refused(tmp_path):
    _, fb = check_selection(_sel([{"tool": "paraemt", "case": "9"}], [{"asked": "gridkit_emt", "used": "paraemt"}]),
                            _offers(tmp_path), "GridKit EMT run")
    assert "it is available, so use it" in fb


def test_phasor_tool_needs_exago(tmp_path):
    _, fb = check_selection(_sel([{"tool": "gridkit_phasor", "case": "IEEE39.case.json"}]), _offers(tmp_path), "g")
    assert "select exago too" in fb


def test_cannot_run(tmp_path):
    sel, fb = check_selection({"action": "cannot_run", "missing": "EMT bus fault",
                               "reason": "only GridKit EMT, which has switches only"}, _offers(tmp_path), "g")
    assert fb is None and sel.cannot_run["missing"] == "EMT bus fault"


def test_named_in_goal():
    assert named_in_goal("compare ParaEMT with GridKit EMT and the HIL") == ["gridkit_emt", "paraemt", "typhoon_hil"]
    assert named_in_goal("a fault in GridKit") == []            # GridKit alone: phasor or EMT, not named


def test_prompt_lists_tools_cases_and_reasons(tmp_path):
    _, user = build_selection_prompt("goal", _offers(tmp_path))
    assert "paraemt (paraemt), kind: EMT: AVAILABLE" in user and "cases (shipped ParaEMT case name): 9, 240" in user
    assert "dpsim (dpsim), kind: EMT: NOT AVAILABLE (not configured)" in user


def test_list_cases_from_cases_dir(tmp_path):
    (tmp_path / "emt" / "Toy").mkdir(parents=True)
    (tmp_path / "emt" / "Toy" / "a.solver.json").write_text("{}")
    (tmp_path / "emt" / "Toy" / "a.case.json").write_text("{}")
    (tmp_path / "cim" / "wscc9").mkdir(parents=True)
    (tmp_path / "cim" / "wscc9" / "EQ.xml").write_text("")
    cfg = load_config(None, cli_overrides={"gridkit_emt.cases_dir": str(tmp_path / "emt"),
                                           "dpsim.cases_dir": str(tmp_path / "cim")})
    assert list_cases("gridkit_emt", cfg) == {"Toy/a.solver.json": str(tmp_path / "emt" / "Toy" / "a.solver.json")}
    assert list_cases("dpsim", cfg) == {"wscc9": str(tmp_path / "cim" / "wscc9")}
    assert list_cases("exago", cfg) == {}                        # cases_dir not set: none listed


# ---------------------------------------------------------------- router session
RUN = {"action": "gridkit_emt_run", "reasoning": "r",
       "studies": [{"label": "open brk", "tmax_s": 1.0,
                    "events": [{"type": "switch", "device": "brk", "t_s": 0.5, "open": True}]}]}
DONE = {"action": "complete", "check": "V fell to 0.5 pu", "decision": "stop", "reasoning": "done",
        "summary": "OVERALL VERDICT: NO CHECKS", "details": "d"}


def _session(tmp_path, replies, goal, offers=None):
    eng = _gk_engine(tmp_path)
    offers = offers or _offers(tmp_path)
    made = []

    def factory(sel):
        made.append(sel)
        return [GridkitEmtAdapter(tmp_path / "toy.solver.json", eng.settings, engine=eng)]

    backend = ScriptedBackend(replies)
    cfg = load_config(None, cli_overrides={"output.workdir": str(tmp_path / "w"),
                                           "output.logs_dir": str(tmp_path / "l")})
    session = RouterAgentLoop(cfg, backend=backend, quiet=True, offers=offers, adapter_factory=factory).run(goal)
    return session, backend, made


def test_session_selects_tools_then_runs_with_replacement(tmp_path):
    pick = _sel([{"tool": "gridkit_emt", "case": "Toy/toy.solver.json", "purpose": "open the breaker"}],
                [{"asked": "dpsim", "used": "gridkit_emt", "why": "both EMT"}])
    session, backend, made = _session(tmp_path, [pick, RUN, DONE, "analysis text"],
                                      "Open the breaker brk at 0.5 s in DPsim and report the voltage")
    assert session.termination_reason == "completed" and session.tools == ["gridkit_emt"]
    assert made[0].choices[0].case == str(tmp_path / "toy.solver.json")
    assert "REPLACEMENTS" in backend.prompts[1][1] and "dpsim was asked for" in backend.prompts[1][1]
    journal = json.loads(session.journal_path.read_text())
    assert journal["selection"]["replacements"][0]["used"] == "gridkit_emt"
    assert journal["llm_events"] == [] and journal["tool_catalog"][-1] == {
        "tool": "dpsim", "kind": "EMT", "available": False, "reasons": ["not configured"], "cases": 0}
    assert journal["token_usage"]["calls"] == 4


def test_session_refused_selection_is_retried(tmp_path):
    bad = _sel([{"tool": "dpsim", "case": "x"}])
    good = _sel([{"tool": "gridkit_emt", "case": "toy"}])
    session, backend, _ = _session(tmp_path, [bad, good, RUN, DONE, "analysis"], "open brk")
    assert session.termination_reason == "completed"
    assert "Selection refused: dpsim is NOT AVAILABLE" in backend.prompts[1][1]


def test_session_cannot_run_stops(tmp_path):
    no = {"action": "cannot_run", "missing": "EMT bus fault", "reason": "no available EMT tool has a fault event"}
    offers = _offers(tmp_path, gridkit_emt=False)
    session, backend, made = _session(tmp_path, [no], "fault at bus 5 in an EMT tool", offers=offers)
    assert session.termination_reason == "no_capable_tool" and made == [] and len(backend.prompts) == 1
    assert session.overall_verdict.startswith("OVERALL VERDICT: NOT RUN — no available tool")
    with pytest.raises(SystemExit) as e:
        cli._exit_for_router(session.termination_reason)
    assert e.value.code == 1


def test_session_selection_fails_after_three_refusals(tmp_path):
    bad = _sel([{"tool": "dpsim", "case": "x"}])
    session, backend, _ = _session(tmp_path, [bad, bad, bad], "g")
    assert session.termination_reason == "selection_failed" and len(backend.prompts) == 3


def test_cli_router_takes_the_goal_only(tmp_path):
    with pytest.raises(SystemExit) as e:
        cli.main(["--tool", "router", "case.m", "a goal"])
    assert "takes the goal only" in str(e.value)
    with pytest.raises(SystemExit):
        cli.main(["--tool", "router", "--paraemt-case", "240", "a goal"])     # flag removed


# ---------------------------------------------------------------- mode
@pytest.mark.parametrize("keys, mode", [
    (["exago"], "Is_steady"), (["paraemt"], "Is_transient"), (["paraemt", "gridkit_emt"], "Is_transient"),
    (["exago", "paraemt"], "Is_steady+Is_transient"), (["exago", "gridkit_phasor"], "Is_chained"),
    (["exago", "typhoon_hil"], "Is_chained"), (["exago", "typhoon_hil", "paraemt"], "Is_chained+Is_transient"),
])
def test_mode_of_the_tools(keys, mode):
    assert mode_of(keys) == mode


def test_mode_must_be_given_exactly_and_match_the_tools(tmp_path):
    tools = [{"tool": "paraemt", "case": "9"}]
    _, fb = check_selection(_sel(tools, mode=""), _offers(tmp_path), "g")
    assert '"mode" must be one of' in fb and "the tools chosen make Is_transient" in fb
    _, fb = check_selection(_sel(tools, mode="transient"), _offers(tmp_path), "g")
    assert '"mode" must be one of' in fb
    _, fb = check_selection(_sel(tools, mode="Is_steady"), _offers(tmp_path), "g")
    assert "mode Is_steady does not match the tools chosen (they make Is_transient)" in fb
    _, fb = check_selection(_sel(tools, mode="Is_HIL"), _offers(tmp_path), "g")
    assert '"mode" must be one of' in fb             # watch mode is not chosen at turn 0
    sel, fb = check_selection(_sel(tools), _offers(tmp_path), "g")
    assert fb is None and sel.mode == "Is_transient" and sel.to_dict()["mode"] == "Is_transient"


def test_selection_prompt_names_the_modes(tmp_path):
    system, _ = build_selection_prompt("g", _offers(tmp_path))
    for m in ("Is_steady", "Is_transient", "Is_steady+Is_transient", "Is_chained", "Is_chained+Is_transient"):
        assert f'"{m}"' in system
    assert "Is_HIL" not in system


# ---------------------------------------------------------------- starting state (before the first LLM call)
def test_gridkit_emt_case_without_state_file_has_no_starting_state(tmp_path):
    good, bad, lost = tmp_path / "a.solver.json", tmp_path / "b" / "b.solver.json", tmp_path / "c.solver.json"
    bad.parent.mkdir()
    _study(good)
    _study(bad, state=False)
    lost.write_text(json.dumps({"system_model_file": "x.case.json", "state_file": "missing.state.json"}))
    assert starting_state("gridkit_emt", str(good)) is None
    assert starting_state("gridkit_emt", str(bad)) == "the study file names no state_file"
    assert "state file not found" in starting_state("gridkit_emt", str(lost))
    assert starting_state("paraemt", "9") is None and starting_state("exago", "x.m") is None


def test_catalog_sets_apart_cases_without_starting_state(tmp_path):
    from agentigrid.router_engine.registry import AVAILABLE, BackendStatus
    root = tmp_path / "emt"
    (root / "b").mkdir(parents=True)
    _study(root / "a.solver.json")
    _study(root / "b" / "b.solver.json", state=False)
    cfg = load_config(None, cli_overrides={"gridkit_emt.cases_dir": str(root)})
    offers = catalog(cfg, statuses=[BackendStatus("gridkit_emt", "GridKit EMT", AVAILABLE, (), ())])
    o = offers[0]
    assert list(o.cases) == ["a.solver.json"] and list(o.no_state) == ["b/b.solver.json"]
    assert "not usable, no starting state: b/b.solver.json" in o.text()
    assert "starts from its own case's operating point" in o.text()
    _, fb = check_selection(_sel([{"tool": "gridkit_emt", "case": "b/b.solver.json"}]), offers, "g")
    assert "has no starting state (the study file names no state_file)" in fb
    _, fb = check_selection(_sel([{"tool": "gridkit_emt", "case": str(root / "b" / "b.solver.json")}]),
                            offers, "g")
    assert "has no starting state" in fb and "not from an ExaGO steady state" in fb
