"""EMT tools in the router: shared events and metrics, the ParaEMT / GridKit EMT / DPsim engines,
and an EMT-only router session with a scripted LLM.

No GridKit and no DPsim run: GridKit EMT's TransientSimulation is a fake script that writes a
CSV in GridKit's layout. ParaEMT runs for real only in ``test_live_paraemt_9bus_fault`` (about
30 s; deselect with ``-k "not live"``).
"""

from __future__ import annotations

import json
import math
import stat
import sys
from pathlib import Path

import numpy as np
import pytest

from agentigrid.config import load_config
from agentigrid.emt import EmtResult, StudyError, metrics, parse_studies
from agentigrid.emt.runs import OK, SKIPPED, run_studies
from agentigrid.gridkit_emt_engine import GridkitEmtEngine, GridkitEmtSettings
from agentigrid.paraemt_engine import ParaemtEngine, ParaemtSettings
from agentigrid.paraemt_parsers.case import ParaemtNetwork
from agentigrid.router_engine.adapters.gridkit_emt import GridkitEmtAdapter
from agentigrid.router_engine.agent_loop import RouterAgentLoop

from tests.hil.test_agent_loop import ScriptedBackend

LOCAL_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "local_config.yaml"


def _live_paraemt():
    """ParaEMT settings from the user's own config, for the live test (None: not configured)."""
    if not LOCAL_CONFIG.exists():
        return None
    s = ParaemtSettings.from_config(load_config(LOCAL_CONFIG))
    if s.missing() or s.develop_dir is None or not (s.develop_dir / "psutils.py").exists():
        return None
    return s


LIVE_PARAEMT = _live_paraemt()


def _net() -> ParaemtNetwork:
    return ParaemtNetwork(case="9", file=Path("pfd_9_1_1.json"), bus_num=tuple(range(1, 10)),
                          bus_name=tuple(f"B{i}" for i in range(1, 10)), bus_basekv=(16.5,) * 9,
                          gen_bus=(1, 2, 3), gen_id=("1", "1", "1"), line_from=(4, 4, 5, 6, 7, 8),
                          line_to=(5, 6, 7, 9, 8, 9), line_id=("1",) * 6, n_xfmr=3, n_load=3, n_ibr=0)


def _pe_engine(tmp_path) -> ParaemtEngine:
    for d in ("main", "dev"):
        (tmp_path / d).mkdir(exist_ok=True)
        (tmp_path / d / "psutils.py").write_text("")
    s = ParaemtSettings(main_dir=tmp_path / "main", develop_dir=tmp_path / "dev", python=Path(sys.executable))
    return ParaemtEngine(s, "9", network=_net())


def _study(*events, tmax=1.0):
    return parse_studies({"studies": [{"label": "s", "tmax_s": tmax, "events": list(events)}]}, 5.0)[0]


FAULT = {"type": "bus_fault", "bus": 5, "t_on_s": 0.1, "t_off_s": 0.15, "phases": "ag", "r_ohm": 2.0}


# ---------------------------------------------------------------- shared events and metrics

def test_parse_studies_checks_form():
    s = parse_studies({"studies": [{"label": "a", "events": [FAULT]}]}, 3.0)[0]
    assert s.tmax_s == 3.0 and s.events[0].phases == "ag" and s.events[0].t_off_s == 0.15
    for bad, why in (({"type": "bus_fault", "bus": 5, "t_on_s": 0.2, "t_off_s": 0.1}, "t_on_s < t_off_s"),
                     ({"type": "boom", "t_s": 1}, "unknown event type"),
                     ({"type": "gen_trip", "bus": 1, "t_s": 9}, "inside the run"),
                     ({"type": "switch", "device": "s", "t_s": 0.5}, "true or false")):
        with pytest.raises(StudyError, match=why):
            parse_studies({"studies": [{"tmax_s": 1.0, "events": [bad]}]}, 1.0)


def test_metrics_from_waveform_magnitudes():
    t = np.linspace(0, 1, 101)
    v1 = np.where((t >= 0.2) & (t < 0.3), 0.4, 1.0)
    res = EmtResult("x", t, {1: v1, 2: np.full_like(t, 1.02)}, {"1 1": 1.0 + 0.001 * np.sin(10 * t)})
    m = metrics(res, first_event_s=0.2, last_event_s=0.3)
    assert m["v_pre_min_pu"] == pytest.approx(1.0)
    assert m["v_min_pu"] == pytest.approx(0.4) and m["v_min_bus"] == 1
    assert m["v_recovered_s"] == pytest.approx(0.0)
    assert m["v_end_max_bus"] == 2
    assert abs(m["speed_dev_max_pu"]) == pytest.approx(0.001, rel=1e-2)


# ---------------------------------------------------------------- ParaEMT mapping

def test_paraemt_fault_and_line_trip_go_to_develop(tmp_path):
    eng = _pe_engine(tmp_path)
    req = eng.request(_study(FAULT, {"type": "line_trip", "from": 5, "to": 4, "t_s": 0.15}))
    assert req["branch"] == "develop" and req["paraemt_dir"].endswith("dev")
    f = req["events"]["bus_fault"]
    assert f["bus_idx"] == 4 and f["type"] == 1 and f["r_ohm"] == [2.0] * 6
    assert f["duration"] == pytest.approx(0.05)
    assert req["events"]["line_trip"]["line_idx"] == 0


def test_paraemt_gen_trip_and_step_on_main(tmp_path):
    req = _pe_engine(tmp_path).request(_study({"type": "gen_trip", "bus": 3, "t_s": 0.5},
                                              {"type": "gov_step", "bus": 2, "t_s": 0.2, "delta_pu": -0.02}))
    assert req["branch"] == "main"
    assert req["events"]["gen_trip"] == {"bus": 3, "gen_idx": 2, "t": 0.5}
    assert req["events"]["step"]["kind"] == "gov" and req["events"]["step"]["gen_idx"] == 1


@pytest.mark.parametrize("events,why", [
    ([{"type": "switch", "device": "x", "t_s": 0.1, "open": True}], "no switch event"),
    ([{"type": "line_trip", "from": 4, "to": 5, "t_s": 0.2}], "only together with a bus fault"),
    ([FAULT, {"type": "line_trip", "from": 4, "to": 5, "t_s": 0.3}], "when the fault clears"),
    ([FAULT, {"type": "gen_trip", "bus": 1, "t_s": 0.5}], "generator position 0"),
    ([{"type": "gen_trip", "bus": 7, "t_s": 0.5}], "no generator at bus 7"),
    ([{**FAULT, "bus": 42}], "bus 42 is not in"),
    ([FAULT, {**FAULT, "bus": 6}], "one bus_fault per run"),
])
def test_paraemt_skips_what_it_cannot_do(tmp_path, events, why):
    from agentigrid.emt.runs import Skip
    with pytest.raises(Skip, match=why):
        _pe_engine(tmp_path).request(_study(*events))


# ---------------------------------------------------------------- GridKit EMT with a fake binary

FAKE_TS = f"""#!{sys.executable}
import json, math, sys
s = json.load(open(sys.argv[1]))
kv, n = 230.0, 201
peak = kv * 1e3 * math.sqrt(2.0 / 3.0)
with open(s["output_file"], "w") as f:
    f.write("t,Bus_1_v[1],Bus_1_v[2],Bus_1_v[3],Machine_G1_omega\\n")
    for k in range(n):
        t = s["tmax"] * k / (n - 1)
        amp = 0.5 if any(e["time"] <= t for e in s["events"]) else 1.0
        ph = [amp * peak * math.cos(2 * math.pi * 60 * t - j * 2 * math.pi / 3) for j in range(3)]
        f.write(f"{{t}},{{ph[0]}},{{ph[1]}},{{ph[2]}},{{1.0 + 1e-4 * t}}\\n")
"""


def _gk_case(tmp_path) -> Path:
    case = {"header": {"case_name": "toy"}, "params": {"freq_base": 60},
            "buses": [{"number": 1, "class": "Bus", "params": {"N": 3, "kv": 230.0}, "mon": ["v"]}],
            "devices": [{"class": "Switch", "id": "brk", "terminals": {"bus1": 1, "bus2": 2}, "params": {"N": 3}},
                        {"class": "Machine", "id": "G1", "terminals": {"bus": 1}, "mon": ["omega"]}]}
    (tmp_path / "toy.case.json").write_text(json.dumps(case))
    (tmp_path / "toy.state.json").write_text("{}")
    study = tmp_path / "toy.solver.json"
    study.write_text(json.dumps({"system_model_file": "toy.case.json", "state_file": "toy.state.json",
                                 "tmax": 1.0, "events": []}))
    return study


def _gk_engine(tmp_path) -> GridkitEmtEngine:
    exe = tmp_path / "TransientSimulation"
    exe.write_text(FAKE_TS)
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return GridkitEmtEngine(GridkitEmtSettings(binary=exe, workers=2), _gk_case(tmp_path))


def test_gridkit_emt_switch_runs_and_others_skip(tmp_path):
    eng = _gk_engine(tmp_path)
    studies = parse_studies({"studies": [
        {"label": "open brk", "tmax_s": 1.0, "events": [{"type": "switch", "device": "brk", "t_s": 0.5, "open": True}]},
        {"label": "fault", "tmax_s": 1.0, "events": [FAULT]},
        {"label": "unknown switch", "tmax_s": 1.0, "events": [{"type": "switch", "device": "zz", "t_s": 0.5,
                                                                "open": False}]}]}, 1.0)
    out = run_studies(eng, studies, tmp_path / "runs")
    assert [o.status for o in out] == [OK, SKIPPED, SKIPPED]
    study = json.loads((out[0].run_dir / "study.solver.json").read_text())
    assert study["events"] == [{"time": 0.5, "devices": {"brk": {"open": [1.0, 1.0, 1.0]}}}]
    assert Path(study["system_model_file"]).is_absolute() and study["rel_tol"] == 1e-4
    m = out[0].metrics
    assert m["v_pre_min_pu"] == pytest.approx(1.0, abs=1e-6)       # space-vector magnitude, pu
    assert m["v_min_pu"] == pytest.approx(0.5, abs=1e-6)
    assert "GridKit EMT has no bus_fault event" in out[1].reason
    assert "no Switch 'zz'" in out[2].reason


# ---------------------------------------------------------------- EMT-only router session

def test_router_session_without_exago(tmp_path):
    eng = _gk_engine(tmp_path)
    adapter = GridkitEmtAdapter(tmp_path / "toy.solver.json", eng.settings, engine=eng)
    run = {"action": "gridkit_emt_run", "reasoning": "r",
           "studies": [{"label": "open brk", "tmax_s": 1.0,
                        "events": [{"type": "switch", "device": "brk", "t_s": 0.5, "open": True}]}]}
    done = {"action": "complete", "check": "V fell to 0.5 pu", "decision": "stop", "reasoning": "done",
            "summary": "OVERALL VERDICT: NO CHECKS", "details": "d"}
    backend = ScriptedBackend([run, done, "analysis text"])
    cfg = load_config(None, cli_overrides={"output.workdir": str(tmp_path / "w"),
                                           "output.logs_dir": str(tmp_path / "l")})
    session = RouterAgentLoop(cfg, [adapter], backend=backend, quiet=True).run("open brk and report")
    assert session.termination_reason == "completed"
    assert session.tools == ["gridkit_emt"]
    system_prompt, first = backend.prompts[0]
    assert "MODE Is_transient" in system_prompt and "gridkit_emt_run" in system_prompt
    assert "MODE Is_steady" not in system_prompt and "MODE Is_chained" not in system_prompt
    assert system_prompt.count("__PLACEHOLDER_FOR_SELMA__") == 2      # the mode block and the tool card
    assert session.mode == "Is_transient"
    assert "No ExaGO in this session" in first
    assert "Voltage from the first event on: lowest 0.5000 pu" in backend.prompts[1][1]
    assert "1 study action(s) run" in session.overall_verdict
    assert session.analysis == "analysis text"


# ---------------------------------------------------------------- ParaEMT for real (about 30 s)

@pytest.mark.skipif(LIVE_PARAEMT is None,
                    reason="needs paraemt.main_dir, develop_dir and python in configs/local_config.yaml")
def test_live_paraemt_9bus_fault(tmp_path):
    eng = ParaemtEngine(LIVE_PARAEMT, "9")
    out = run_studies(eng, [_study({**FAULT, "phases": "abcg", "r_ohm": 1.0}, tmax=0.3)], tmp_path)
    o = out[0]
    assert o.status == OK, o.reason
    assert o.metrics["v_pre_min_pu"] == pytest.approx(0.9956, abs=1e-3)
    assert o.metrics["v_min_bus"] == 5 and o.metrics["v_min_pu"] < 0.1
    assert o.metrics["v_recovered_s"] is not None
    assert not any((LIVE_PARAEMT.develop_dir / n).exists()
                   for n in ("emt_x.csv", "result.json"))                              # nothing in the clone
