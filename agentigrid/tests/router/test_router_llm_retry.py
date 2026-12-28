"""LLM retry in the router and HIL loops (llm.retry, api_error / quota_exhausted), and the
router journal records needed to repeat a session (LLM settings, tool settings, input hashes).

No simulator runs: GridKit EMT's TransientSimulation is the fake script of test_emt_tools.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from agentigrid import cli
from agentigrid.backends.base import LLMResponse
from agentigrid.config import load_config
from agentigrid.gridkit_engine import agent_loop as gk_loop
from agentigrid.gridkit_engine.settings import GridkitSettings
from agentigrid.hil_engine.agent_loop import HilAgentLoop
from agentigrid.hil_engine.settings import HilSettings
from agentigrid.router_engine.adapters.exago import ExagoAdapter
from agentigrid.router_engine.adapters.gridkit_emt import GridkitEmtAdapter
from agentigrid.router_engine.agent_loop import RouterAgentLoop

from tests.hil.helpers import FakeHil, network
from tests.hil.test_agent_loop import ScriptedBackend
from tests.router.test_emt_tools import _gk_engine

E503 = "OpenAI API error: Error code: 503 - {'status': 'UNAVAILABLE', 'message': 'high demand'}"
E429Q = "OpenAI API error: Error code: 429 - {'error': {'code': 'insufficient_quota', 'message': 'You exceeded your current quota'}}"
E401 = "OpenAI API error: Error code: 401 - {'error': {'code': 'invalid_api_key'}}"


class FlakyBackend(ScriptedBackend):
    """ScriptedBackend that can also return a failed call: ("error", text, kind)."""

    def complete(self, system_prompt, user_prompt, temperature=None):
        if self.replies and isinstance(self.replies[0], tuple):
            self.prompts.append((system_prompt, user_prompt))
            _, text, kind = self.replies.pop(0)
            return LLMResponse(raw_text=text, json_data=None, json_error=text, model="scripted",
                               backend="scripted", prompt_tokens=None, completion_tokens=None, error_kind=kind)
        return super().complete(system_prompt, user_prompt, temperature)


def _cfg(tmp_path):
    return load_config(None, cli_overrides={"output.workdir": str(tmp_path / "w"),
                                           "output.logs_dir": str(tmp_path / "l")})


RUN = {"action": "gridkit_emt_run", "reasoning": "r",
       "studies": [{"label": "open brk", "tmax_s": 1.0,
                    "events": [{"type": "switch", "device": "brk", "t_s": 0.5, "open": True}]}]}
DONE = {"action": "complete", "check": "V fell to 0.5 pu", "decision": "stop", "reasoning": "done",
        "summary": "OVERALL VERDICT: NO CHECKS", "details": "d"}


def _router(tmp_path, replies):
    eng = _gk_engine(tmp_path)
    adapter = GridkitEmtAdapter(tmp_path / "toy.solver.json", eng.settings, engine=eng)
    backend = FlakyBackend(replies)
    waits: list[float] = []
    loop = RouterAgentLoop(_cfg(tmp_path), [adapter], backend=backend, quiet=True, sleep=waits.append)
    return loop, backend, waits


# ---------------------------------------------------------------- router: retry
def test_router_rate_limit_is_retried_then_session_completes(tmp_path):
    loop, backend, waits = _router(tmp_path, [("error", E503, "transient"), ("error", E503, "transient"),
                                              RUN, DONE, "analysis text"])
    session = loop.run("open brk and report")
    assert session.termination_reason == "completed"
    assert waits == [10, 30]                                   # llm.retry.backoff_s
    journal = json.loads(session.journal_path.read_text())
    assert [(e["phase"], e["turn"], e["outcome"]) for e in journal["llm_events"]] == [
        ("search", 1, "retry"), ("search", 1, "retry")]
    assert journal["token_usage"]["calls"] == 3                # failed attempts are not in the ledger
    assert session.analysis == "analysis text"


def test_router_retries_exhausted_ends_as_api_error(tmp_path):
    loop, backend, waits = _router(tmp_path, [("error", E503, "transient")] * 6)
    session = loop.run("open brk and report")
    assert session.termination_reason == "api_error"
    assert waits == [10, 30, 60, 120, 240] and len(backend.prompts) == 6
    assert session.analysis is None                            # no analysis call after an API error
    journal = json.loads(session.journal_path.read_text())
    assert journal["termination_reason"] == "api_error"
    assert [e["outcome"] for e in journal["llm_events"]] == ["retry"] * 5 + ["api_error"]


def test_router_quota_exhausted_not_retried(tmp_path, capsys):
    loop, backend, waits = _router(tmp_path, [("error", E429Q, "quota")])
    session = loop.run("open brk and report")
    assert session.termination_reason == "quota_exhausted"
    assert waits == [] and len(backend.prompts) == 1
    assert "[LLM] Session ended: quota_exhausted after 1 attempt(s)" in capsys.readouterr().out


def test_router_api_error_at_objective_extraction(tmp_path):
    case = tmp_path / "case.m"
    case.write_text("function mpc = case\n")
    adapter = ExagoAdapter(case, {"pflow": tmp_path / "pflow"})
    backend = FlakyBackend([("error", E401, "fatal")])
    session = RouterAgentLoop(_cfg(tmp_path), [adapter], backend=backend, quiet=True,
                              sleep=lambda s: None).run("solve the power flow")
    assert session.termination_reason == "api_error" and len(backend.prompts) == 1
    journal = json.loads(session.journal_path.read_text())
    assert journal["llm_events"][0]["phase"] == "objective_extraction"
    assert journal["tool_settings"]["exago"]["binaries"] == {"pflow": str(tmp_path / "pflow")}


@pytest.mark.parametrize("termination,code", [("api_error", 3), ("quota_exhausted", 4),
                                              ("parse_failures", 1), ("error", 1),
                                              ("completed", None), ("max_turns", None)])
def test_router_exit_codes(termination, code):
    if code is None:
        cli._exit_for_router(termination)
    else:
        with pytest.raises(SystemExit) as e:
            cli._exit_for_router(termination)
        assert e.value.code == code


# ---------------------------------------------------------------- router: journal records
def test_router_journal_records_llm_tool_settings_and_inputs(tmp_path):
    loop, _, _ = _router(tmp_path, [RUN, DONE, "analysis text"])
    session = loop.run("open brk and report")
    journal = json.loads(session.journal_path.read_text())
    llm = journal["llm_settings"]
    for key in ("backend", "model", "temperature", "reasoning_effort", "max_tokens", "retry"):
        assert key in llm
    assert llm["retry"]["backoff_s"][:2] == [10, 30]
    assert journal["router_settings"] == {"max_turns": 20, "continue_on_fail": False}
    gk = journal["tool_settings"]["gridkit_emt"]
    assert gk["rel_tol"] == 1e-4 and gk["workers"] == 2 and "commit" in gk
    files = {f["role"]: f for f in journal["input_files"]}
    study = files["GridKit EMT study (.solver.json)"]
    assert study["sha256"] == hashlib.sha256((tmp_path / "toy.solver.json").read_bytes()).hexdigest()
    assert files["GridKit EMT case"]["bytes"] == (tmp_path / "toy.case.json").stat().st_size
    assert "api_key" not in json.dumps(journal).lower()


def test_gridkit_open_external_journal_records_settings(tmp_path, monkeypatch):
    """Router mode: the GridKit journal carries the LLM settings, damping_in_verdict and check options."""
    monkeypatch.setattr(gk_loop, "load_case", lambda p: {})
    monkeypatch.setattr(gk_loop, "create_element_map", lambda p, d: ({"case_name": "toy"}, None))
    cfg = _cfg(tmp_path)
    settings = GridkitSettings.from_config(cfg, damping_in_verdict=False, damping_method="prony")
    loop = gk_loop.GridkitAgentLoop(cfg, settings=settings, backend=ScriptedBackend([]), quiet=True)
    (tmp_path / "gk").mkdir()
    loop.open_external(tmp_path / "toy.case.json", "goal", tmp_path / "gk")
    journal = json.loads(loop.export_journal().read_text())
    assert journal["damping_in_verdict"] is False
    assert journal["llm_settings"]["model"] == cfg.llm.model
    assert journal["check_options"]["damping_method"] == "prony"


# ---------------------------------------------------------------- HIL loop: retry
def _hil(tmp_path, replies):
    cfg = _cfg(tmp_path)
    settings = HilSettings.from_config(cfg, max_iterations=5, exago_workdir=tmp_path / "none")
    backend = FlakyBackend(replies)
    waits: list[float] = []
    loop = HilAgentLoop(cfg, settings=settings, backend=backend, device=FakeHil(), quiet=True,
                        sleep=waits.append)
    session = loop.run("small.tse", "close lin 2-4", network=network())
    return session, json.loads(session.journal_path.read_text()), backend, waits


def test_hil_rate_limit_is_retried(tmp_path):
    session, journal, _, waits = _hil(tmp_path, [("error", E503, "transient"),
                                                 {"action": "complete", "summary": "s", "details": "d"}])
    assert session.termination_reason == "completed" and waits == [10]
    assert journal["termination_reason"] == "completed"
    assert [(e["iteration"], e["outcome"]) for e in journal["llm_events"]] == [(1, "retry")]


def test_hil_quota_exhausted_ends_session(tmp_path):
    session, journal, backend, waits = _hil(tmp_path, [("error", E429Q, "quota")])
    assert session.termination_reason == "quota_exhausted" and waits == [] and len(backend.prompts) == 1
    assert journal["llm_events"][0]["outcome"] == "quota_exhausted"
