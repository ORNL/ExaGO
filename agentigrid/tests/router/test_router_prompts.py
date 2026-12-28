"""Router system prompts by mode (Is_steady, Is_transient, Is_chained, Is_HIL and the two
combinations), the EMT verdict placeholder, and the mode a session uses. No simulator runs."""

from __future__ import annotations

import json

import pytest

from agentigrid.config import load_config
from agentigrid.prompts.router import EMT_VERDICT, MODES, build_analysis_prompt, build_system_prompt
from agentigrid.router_engine.adapters.base import ToolAdapter
from agentigrid.router_engine.adapters.gridkit_emt import GridkitEmtAdapter
from agentigrid.router_engine.agent_loop import RouterAgentLoop

from tests.hil.test_agent_loop import ScriptedBackend
from tests.router.test_emt_tools import _gk_engine
from tests.router.test_selection import DONE, RUN, _offers, _sel

CARDS = [("Tool", "words", "TOOL CARD TEXT")]
SELMA = "__PLACEHOLDER_FOR_SELMA__"


@pytest.mark.parametrize("mode, blocks", [
    ("Is_steady", ["Is_steady"]), ("Is_transient", ["Is_transient"]),
    ("Is_steady+Is_transient", ["Is_steady", "Is_transient"]), ("Is_chained", ["Is_chained"]),
    ("Is_chained+Is_transient", ["Is_chained", "Is_transient"]), ("Is_HIL", ["Is_HIL"]),
])
def test_prompt_has_the_mode_blocks_and_no_other(mode, blocks):
    p = build_system_prompt(CARDS, mode=mode)
    for b in ("Is_steady", "Is_transient", "Is_chained", "Is_HIL"):
        assert (f"MODE {b}:" in p) == (b in blocks)
    assert p.startswith("You are AgentiGrid") and p.rstrip().endswith("TOOL CARD TEXT")
    assert "decides every verdict" not in p
    # One protocol: the common one, or the watch session's own.
    assert p.count("CHECK BEFORE YOU GO ON") == 1 and p.count("RULES\n") == 1
    assert ("HOW A WATCH SESSION WORKS" in p) == (mode == "Is_HIL")


@pytest.mark.parametrize("mode", MODES)
def test_emt_verdict_is_selma_placeholder_in_every_emt_prompt(mode):
    emt = "Is_transient" in mode
    assert (SELMA in build_system_prompt(CARDS, mode=mode)) == emt
    assert (SELMA in build_analysis_prompt("g", "m", mode=mode)[0]) == emt


def test_placeholder_is_in_large_letters():
    lines = EMT_VERDICT.splitlines()
    assert len(lines) >= 5 and any(SELMA in line for line in lines) and set(lines[0]) == {"#"}


def test_no_switchboard_return_and_no_old_no_exago_text():
    for mode in MODES:
        p = build_system_prompt(CARDS, mode=mode)
        assert "switchboard" not in p and "There is no ExaGO in this session" not in p


def test_steady_and_chained_say_who_takes_steady_states():
    assert "no tool takes a steady" in build_system_prompt(CARDS, mode="Is_steady")
    chained = build_system_prompt(CARDS, mode="Is_chained")
    assert '"start_from": "latest"' in chained and "repeated on the HIL" in chained
    assert "line-to-neutral" in chained and "line-to-neutral" not in build_system_prompt(CARDS, mode="Is_steady")


def test_analysis_headings_follow_the_mode():
    steady = build_analysis_prompt("g", "m", mode="Is_steady")[0]
    chained = build_analysis_prompt("g", "m", mode="Is_chained")[0]
    both = build_analysis_prompt("g", "m", mode="Is_steady+Is_transient")[0]
    watch = build_analysis_prompt("g", "m", mode="Is_HIL")[0]
    assert "1. What was done" in steady and "Transient response" not in steady and "handoff" not in steady
    assert "The handoff and the agreement between the tools" in chained
    assert "Steady state, step by step" in both and "Transient response, study by study" in both
    assert "The agent's actions" in watch and "EMT verdict" not in watch


def test_unknown_mode_is_an_error():
    with pytest.raises(ValueError, match="unknown router mode"):
        build_system_prompt(CARDS, mode="Is_everything")


# ---------------------------------------------------------------- the mode a session uses
class _NotReadyExago(ToolAdapter):
    name, title, actions = "exago", "ExaGO", ("exago_solve",)

    def ready(self):
        return "ExaGO binary not found"


def test_session_uses_the_mode_of_the_tools_that_started(tmp_path):
    """Turn 0 chooses ExaGO and GridKit EMT (Is_steady+Is_transient); ExaGO cannot start, so the
    session prompt is Is_transient and the journal says why."""
    eng = _gk_engine(tmp_path)
    offers = _offers(tmp_path)

    def factory(sel):
        return [_NotReadyExago(), GridkitEmtAdapter(tmp_path / "toy.solver.json", eng.settings, engine=eng)]

    pick = _sel([{"tool": "exago", "case": "case9.m"}, {"tool": "gridkit_emt", "case": "toy"}])
    assert pick["mode"] == "Is_steady+Is_transient"
    backend = ScriptedBackend([pick, RUN, DONE, "analysis"])
    cfg = load_config(None, cli_overrides={"output.workdir": str(tmp_path / "w"),
                                           "output.logs_dir": str(tmp_path / "l")})
    session = RouterAgentLoop(cfg, backend=backend, quiet=True, offers=offers, adapter_factory=factory).run("g")
    assert session.termination_reason == "completed" and session.mode == "Is_transient"
    assert "MODE Is_transient" in backend.prompts[1][0] and "MODE Is_steady" not in backend.prompts[1][0]
    journal = json.loads(session.journal_path.read_text())
    assert journal["mode"] == "Is_transient" and journal["selection"]["mode"] == "Is_steady+Is_transient"
    assert "mode Is_steady+Is_transient chosen, Is_transient used: exago: ExaGO binary not found" \
        in json.dumps(journal)
    assert SELMA in backend.prompts[-1][0]                # the analysis prompt (EMT)
