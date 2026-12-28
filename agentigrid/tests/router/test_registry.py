"""Backend registry and scan (router_engine/registry.py) on a fake install tree.

No simulator runs: binaries are empty executable files, the ParaEMT and DPsim
"Python environments" are small shell scripts that answer the import check.
"""

from __future__ import annotations

import dataclasses
import json
import stat
from pathlib import Path

import pytest
import yaml

from agentigrid.cli import main
from agentigrid.config import load_config
from agentigrid.router_engine import registry
from agentigrid.router_engine.registry import AVAILABLE, NOT_INSTALLED, NOT_INTEGRATED

KEYS = ["exago", "gridkit_phasor", "gridkit_emt", "paraemt", "typhoon_hil", "dpsim"]


def _exe(path: Path, text: str = "#!/bin/sh\nexit 0\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _python(path: Path, ok: bool) -> Path:
    """A fake interpreter: answers the import check (ok) or fails like a missing module."""
    body = ('echo "Python 3.12.3; numpy 2.0.1"\nexit 0\n' if ok else
            'echo "ModuleNotFoundError: No module named \'dpsimpy\'" >&2\nexit 1\n')
    return _exe(path, "#!/bin/sh\n" + body)


def _paraemt_clone(root: Path, develop: bool) -> Path:
    for name in ("main_step1_simulation.py", "Lib_BW.py"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("")
    (root / "psutils.py").write_text("def initialize_bus_fault():\n    pass\n" if develop else "")
    (root / "cases").mkdir(exist_ok=True)
    (root / "cases" / "pfd_9_1_1.json").write_text("{}")
    (root / "models").mkdir(exist_ok=True)
    return root


def _config(tmp_path: Path, sections: dict) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(sections))
    return path


@pytest.fixture
def full_install(tmp_path):
    """Every backend installed (DPsim too), under tmp_path."""
    exago = tmp_path / "exago_bin"
    _exe(exago / "pflow")
    _exe(exago / "opflow")
    gk = tmp_path / "gk_phasor"
    _exe(gk / "DynamicSimulation")
    _exe(gk / "ContingencyAnalysis")
    emt = tmp_path / "gk_emt"
    _exe(emt / "TransientSimulation")
    main_dir = _paraemt_clone(tmp_path / "ParaEMT", develop=False)
    dev_dir = _paraemt_clone(tmp_path / "ParaEMT_develop", develop=True)
    paraemt_py = _python(main_dir / ".venv" / "bin" / "python", ok=True)
    typhoon = tmp_path / "typhoon"
    _exe(typhoon / "typhoon_hil.exe")
    dpsim_py = _python(tmp_path / "dpsim_env" / "python", ok=True)
    return _config(tmp_path, {
        "exago": {"binary_dir": str(exago)},
        "gridkit": {"binary_dir": str(gk)},
        "gridkit_emt": {"binary_dir": str(emt)},
        "paraemt": {"main_dir": str(main_dir), "develop_dir": str(dev_dir), "python": str(paraemt_py)},
        "hil": {"typhoon_dir": str(typhoon)},
        "dpsim": {"python": str(dpsim_py)},
    })


def _by_key(results):
    return {r.key: r for r in results}


def test_registry_lists_every_known_backend():
    assert [b.key for b in registry.BACKENDS] == KEYS
    for b in registry.BACKENDS:
        d = b.describe()
        assert "probe" not in d
        assert d["domain"] and d["case_input"] and d["results_output"] and d["time_step"]


def test_full_install_statuses(full_install):
    res = _by_key(registry.scan(load_config(full_install)))
    assert [r for r in res] == KEYS
    # AgentiGrid has an engine, parsers and a router adapter for every backend
    for k in KEYS:
        assert res[k].status == AVAILABLE, res[k].reasons()
        assert res[k].reasons() == []


def test_missing_integration_module_is_reported(full_install):
    import dataclasses
    b = dataclasses.replace(registry.get("paraemt"), engine="agentigrid.no_such_engine")
    r = registry.scan_one(b, load_config(full_install))
    assert r.status == NOT_INTEGRATED and r.reasons() == ["engine: agentigrid.no_such_engine does not exist"]


def test_nothing_configured(tmp_path):
    cfg = load_config(_config(tmp_path, {
        "exago": {"binary_dir": str(tmp_path / "none")},
        "gridkit": {"binary_dir": str(tmp_path / "none")},
        "hil": {"typhoon_dir": str(tmp_path / "none")},
        "dpsim": {"python": str(tmp_path / "none" / "python")},
    }))
    res = _by_key(registry.scan(cfg))
    assert all(r.status == NOT_INSTALLED for r in res.values())
    assert any("not configured (set gridkit_emt.binary_dir)" in r for r in res["gridkit_emt"].reasons())
    assert any("not configured (set paraemt.main_dir)" in r for r in res["paraemt"].reasons())
    assert any("Python not found" in r for r in res["dpsim"].reasons())


def test_paraemt_details(tmp_path, full_install):
    cfg = load_config(full_install)
    r = registry.scan(cfg, ["paraemt"])[0]
    items = {i.what: i for i in r.install}
    assert items["ParaEMT main clone"].ok
    assert items["ParaEMT Develop clone (bus fault, line trip)"].ok
    assert items["shipped cases"].detail == "pfd_9_1_1.json"
    assert "numpy 2.0.1" in items["ParaEMT Python environment"].detail
    # the venv python is used as configured, not resolved to the interpreter it links to
    assert str(cfg.paraemt.python).endswith("ParaEMT/.venv/bin/python")


def test_only_configured_paths_are_checked(tmp_path):
    """Nothing is guessed: an unset Python is "not configured", even if one exists nearby."""
    main_dir = _paraemt_clone(tmp_path / "ParaEMT", develop=False)
    _python(main_dir / ".venv" / "bin" / "python", ok=True)          # present but not configured
    cfg = load_config(_config(tmp_path, {"paraemt": {"main_dir": str(main_dir)}}))
    para, dpsim = registry.scan(cfg, ["paraemt", "dpsim"])
    assert para.status == NOT_INSTALLED
    assert "ParaEMT Python environment: not configured (set paraemt.python)" in para.reasons()
    assert dpsim.status == NOT_INSTALLED
    assert dpsim.reasons()[0] == "dpsimpy (DPsim Python package): not configured (set dpsim.python)"


def test_paraemt_develop_without_bus_fault_is_reported_not_blocking(tmp_path, full_install):
    cfg = load_config(full_install)
    (cfg.paraemt.develop_dir / "psutils.py").write_text("")       # main code, not Develop
    r = registry.scan(cfg, ["paraemt"])[0]
    dev = next(i for i in r.install if i.what.startswith("ParaEMT Develop"))
    assert not dev.ok and not dev.required and "initialize_bus_fault" in dev.detail
    assert r.status == AVAILABLE                                     # still installed


def test_paraemt_broken_python(tmp_path, full_install):
    cfg = load_config(full_install)
    _python(cfg.paraemt.python, ok=False)
    r = registry.scan(cfg, ["paraemt"])[0]
    assert r.status == NOT_INSTALLED
    assert any("ModuleNotFoundError" in x for x in r.reasons())


def test_exago_needs_pflow_or_opflow(tmp_path, full_install):
    cfg = load_config(full_install)
    (cfg.exago.binary_dir / "pflow").unlink()
    (cfg.exago.binary_dir / "opflow").unlink()
    r = registry.scan(cfg, ["exago"])[0]
    assert r.status == NOT_INSTALLED
    assert r.reasons()[0].startswith("pflow / opflow binary (router): none in")


def test_failing_probe_does_not_hide_others(tmp_path, full_install):
    cfg = load_config(full_install)

    def boom(_cfg):
        raise RuntimeError("broken")
    broken = dataclasses.replace(registry.get("gridkit_emt"), probe=boom)
    r = registry.scan_one(broken, cfg)
    assert r.status == NOT_INSTALLED and "RuntimeError: broken" in r.reasons()[0]
    assert len(registry.scan(cfg)) == len(KEYS)


def test_cli_backends_text_and_json(full_install, capsys):
    main(["backends", "--config", str(full_install), "--brief"])
    text = capsys.readouterr().out
    for b in registry.BACKENDS:
        assert b.name in text
    main(["backends", "--config", str(full_install), "--json", "paraemt", "dpsim"])
    data = json.loads(capsys.readouterr().out)
    assert [d["key"] for d in data] == ["paraemt", "dpsim"]
    assert data[0]["status"] == AVAILABLE and data[0]["events"]


def test_cli_backends_unknown_key(full_install):
    with pytest.raises(SystemExit):
        main(["backends", "--config", str(full_install), "pscad"])
