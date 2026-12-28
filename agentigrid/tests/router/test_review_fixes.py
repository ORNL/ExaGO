"""Fixes from the 2026-12-28 review of the router branch, and ParaEMT's model checks.
No simulator runs (fake ExaGO binary; the ParaEMT wrapper's checks on fake model data)."""

from __future__ import annotations

import importlib.util
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentigrid.config import load_config
from agentigrid.paraemt_engine import ParaemtSettings
from agentigrid.prompts.router import build_system_prompt
from agentigrid.router_engine.adapters.base import Context, ToolAdapter
from agentigrid.router_engine.adapters.exago import ExagoAdapter
from agentigrid.router_engine.adapters.paraemt import ParaemtAdapter
from agentigrid.router_engine.agent_loop import RouterAgentLoop, RouterSession
from agentigrid.router_engine.state import StateStore

from tests.hil.test_agent_loop import ScriptedBackend

ROOT = Path(__file__).resolve().parents[2]
CASE9 = ROOT / "data" / "exago" / "examples" / "case9modalt.m"
WRAPPER = ROOT / "agentigrid" / "paraemt_engine" / "wrapper" / "run_paraemt.py"


def _cfg(tmp_path):
    return load_config(None, cli_overrides={"output.workdir": str(tmp_path / "w"),
                                           "output.logs_dir": str(tmp_path / "l")})


# 1. ParaEMT's dynamic data workbook is in models/, not cases/
def test_paraemt_input_files_point_at_models(tmp_path):
    s = ParaemtSettings(main_dir=tmp_path / "main", develop_dir=None, python=None)
    files = dict((role, p) for p, role in ParaemtAdapter("9", s).input_files())
    assert files["ParaEMT main power flow"] == tmp_path / "main" / "cases" / "pfd_9_1_1.json"
    assert files["ParaEMT main dynamic data"] == tmp_path / "main" / "models" / "9bus_psse" / "9bus.xlsx"


# 2. ExaGO / GridKit / HIL rows are not "study actions" in the NO CHECKS line
def test_overall_counts_only_study_actions(tmp_path):
    loop = RouterAgentLoop(_cfg(tmp_path), adapters=[], backend=ScriptedBackend([]), quiet=True)
    loop._watch, loop._stopped, loop._tools, loop._store = False, None, [], StateStore()
    loop._session = RouterSession(goal="g", session_dir=tmp_path)
    loop._session.rows = [{"tool": "ExaGO"}, {"tool": "GridKit"}, {"tool": "HIL"}, {"tool": "paraemt"}]
    assert "1 study action(s) run" in loop._overall()


# 3. An ExaGO solve that times out stops the study instead of failing the session
@pytest.mark.skipif(not CASE9.exists(), reason="case9modalt.m not in data/exago/examples")
def test_exago_timeout_stops_the_study(tmp_path):
    exe = tmp_path / "pflow"
    exe.write_text("#!/bin/sh\nsleep 5\n")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    adapter = ExagoAdapter(CASE9, {"pflow": exe}, timeout=0.5)
    res = adapter.handle("exago_solve", {"commands": []}, Context(StateStore(), tmp_path, 1, lambda s: None))
    assert res.stop and "timed out after 0.5 s" in res.stop
    assert "TIMED OUT after 0.5 s" in res.text and res.record["exago"]["timed_out"] is True


# 4. Mixed sessions: EMT tools use no steady state
def test_system_prompt_says_emt_tools_use_no_steady_state():
    prompt = build_system_prompt([("ExaGO", "power flow", "card")], mode="Is_chained")
    assert "Every tool works from a steady state" not in prompt
    assert "starts from its own case's operating point" in prompt


# 5. No tool could start: the verdict gives each tool's reason
class _NotReady(ToolAdapter):
    name, title, actions = "paraemt", "ParaEMT", ("paraemt_run",)

    def ready(self):
        return "ParaEMT case file not found: /x/pfd_9_1_1.json"


def test_not_run_verdict_gives_the_reasons(tmp_path):
    session = RouterAgentLoop(_cfg(tmp_path), [_NotReady()], backend=ScriptedBackend([]), quiet=True).run("g")
    assert session.termination_reason == "not_run"
    assert session.overall_verdict == ("OVERALL VERDICT: NOT RUN — no tool could be started: "
                                       "paraemt: ParaEMT case file not found: /x/pfd_9_1_1.json.")


# 8. ParaEMT: a model in the case that ParaEMT does not have is an error, and so is a step
#    on a generator without the model it acts on
def _wrapper():
    spec = importlib.util.spec_from_file_location("run_paraemt", WRAPPER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _dyd(**kw):
    base = dict(gen_n=3, gen_genrou_n=3, exc_n=3, exc_sexs_n=3, exc_type=["SEXS"] * 3, gov_n=3,
                gov_tgov1_n=1, gov_hygov_n=1, gov_gast_n=1, pss_n=0, pss_ieeest_n=0, pss_type=[],
                gov_tgov1_idx=[0.0], gov_hygov_idx=[1.0], gov_gast_idx=[2.0], exc_sexs_idx=[0.0, 1.0, 2.0])
    return SimpleNamespace(**{**base, **kw})


PFD = SimpleNamespace(gen_bus=[1, 2, 3], gen_id=["1 ", "1 ", "1 "])


def test_wrapper_accepts_supported_models():
    w = _wrapper()
    w.check_models(_dyd())
    for k in range(3):
        w.check_step_model(PFD, _dyd(), k, "gov")
        w.check_step_model(PFD, _dyd(), k, "exc")


def test_wrapper_refuses_unsupported_models():
    w = _wrapper()
    with pytest.raises(ValueError, match=r"1 of 3 exciter models are not supported by ParaEMT \(it has SEXS\) "
                                         r"\(types in the case: ESST1A\)"):
        w.check_models(_dyd(exc_sexs_n=2, exc_type=["SEXS", "ESST1A", "SEXS"]))
    with pytest.raises(ValueError, match="1 of 3 governor models"):
        w.check_models(_dyd(gov_gast_n=0))
    with pytest.raises(ValueError, match=r"2 of 2 stabilizer models .*\(types in the case: PSS2A\)"):
        w.check_models(_dyd(pss_n=2, pss_type=["PSS2A", "PSS2A"]))


def test_wrapper_refuses_step_without_model():
    w = _wrapper()
    with pytest.raises(ValueError, match="governor step: generator 3 1 has no governor model"):
        w.check_step_model(PFD, _dyd(gov_gast_idx=[]), 2, "gov")
    with pytest.raises(ValueError, match="exciter step: generator 2 1 has no exciter model"):
        w.check_step_model(PFD, _dyd(exc_sexs_idx=[0.0, 2.0]), 1, "exc")


# Wrapper as a temporary patch: commit warning and fingerprint
def test_paraemt_commit_warning_off_the_verified_commit(tmp_path, monkeypatch):
    from agentigrid.paraemt_engine import ParaemtEngine
    from agentigrid.paraemt_engine.settings import VERIFIED_COMMITS
    from agentigrid.router_engine import registry
    from tests.router.test_emt_tools import _net
    eng = ParaemtEngine(ParaemtSettings(main_dir=tmp_path, develop_dir=tmp_path, python=None), "9", network=_net())
    monkeypatch.setattr(registry, "full_commit", lambda p: VERIFIED_COMMITS["main"])
    assert eng.commit_warning("main", tmp_path) is None
    assert "checked against ab6f7713 only" in eng.commit_warning("develop", tmp_path)


def test_paraemt_settings_record_wrapper_fingerprint():
    import hashlib
    from agentigrid.paraemt_engine.settings import WRAPPER
    s = ParaemtSettings(main_dir=None, develop_dir=None, python=None)
    rec = ParaemtAdapter("9", s).settings()
    assert rec["wrapper_sha256"] == hashlib.sha256(WRAPPER.read_bytes()).hexdigest()
    assert "commit_wrapper" not in rec and rec["verified_commits"]["develop"].startswith("ab6f7713")
