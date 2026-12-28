"""Backend registry: every simulator AgentiGrid knows, and a scan of which ones can be used.

Two layers:

* ``BACKENDS`` is written by hand, once per simulator: what it simulates, which events
  it has, its input and output files, its time step, and the AgentiGrid modules
  (engine, parsers, router adapter) that operate it. A program cannot tell us what it
  can do, so this part is not scanned.
* ``scan(cfg)`` checks, on this machine and with this config, whether each backend is
  installed (binaries, clones, Python environment) and whether AgentiGrid has the code
  to operate it. It checks only the paths the user wrote in the config (no search,
  no guessing); it starts no simulator and changes no file.

The result of a scan is one ``BackendStatus`` per backend:

  available                  installed and AgentiGrid can operate it
  installed, not integrated  found on this machine, but an AgentiGrid engine, parser or
                             adapter is missing
  not installed              a required install item is missing or not configured

Only "available" backends may be offered to a router session; the others are reported
with their reasons, never imitated by another tool.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

from agentigrid.config import AppConfig

AVAILABLE = "available"
NOT_INTEGRATED = "installed, not integrated"
NOT_INSTALLED = "not installed"

_EXAGO_APPS = ("pflow", "opflow", "scopflow", "tcopflow", "sopflow", "dcopflow")
_ROUTER_EXAGO_APPS = ("pflow", "opflow")      # what the router's ExaGO adapter runs
_PROBE_TIMEOUT_S = 120


# ---------------------------------------------------------------------------
# What a scan finds
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Item:
    """One thing a scan checked."""
    what: str                 # e.g. "TransientSimulation binary"
    ok: bool
    detail: str = ""          # path, version or reason
    required: bool = True     # False: reported only, does not decide the status


@dataclass(frozen=True)
class BackendStatus:
    key: str
    name: str
    status: str
    install: tuple[Item, ...]
    integration: tuple[Item, ...]
    commit: Optional[str] = None      # commit of the checkout the binaries or scripts are in

    @property
    def available(self) -> bool:
        return self.status == AVAILABLE

    def reasons(self) -> list[str]:
        """Why the backend is not available (empty when it is)."""
        return [f"{i.what}: {i.detail}" for i in (*self.install, *self.integration)
                if i.required and not i.ok]


# ---------------------------------------------------------------------------
# What each backend is (hand-written)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Backend:
    key: str
    name: str
    domain: str                        # steady state | phasor dynamics | EMT | real-time HIL
    studies: tuple[str, ...]           # what it can be asked to do
    events: tuple[str, ...]            # disturbances it can apply ((): none)
    case_input: str
    results_output: str
    time_step: str
    synonyms: str                      # words in a goal that mean this backend
    config_section: str                # where its paths are set
    engine: Optional[str]              # AgentiGrid module that runs it
    parsers: Optional[str]             # AgentiGrid module that reads its files
    adapter: Optional[str]             # router adapter module
    notes: tuple[str, ...] = ()
    probe: Callable[[AppConfig], tuple[list[Item], Optional[str]]] = field(default=None, repr=False)

    def describe(self) -> dict:
        """The hand-written part, for reports and for the router's LLM."""
        d = asdict(self)
        d.pop("probe")
        return d


# ---------------------------------------------------------------------------
# Helpers for the probes
# ---------------------------------------------------------------------------

def _file(what: str, path: Optional[Path], required: bool = True, config_key: str = "") -> Item:
    if path is None:
        return Item(what, False, f"not configured (set {config_key})" if config_key else "not configured",
                    required)
    if path.is_file():
        return Item(what, True, str(path), required)
    return Item(what, False, f"not found: {path}", required)


def _dir(what: str, path: Optional[Path], config_key: str, must_contain: tuple[str, ...] = ()) -> Item:
    if path is None:
        return Item(what, False, f"not configured (set {config_key})")
    if not path.is_dir():
        return Item(what, False, f"not found: {path}")
    missing = [m for m in must_contain if not (path / m).exists()]
    if missing:
        return Item(what, False, f"{path} lacks {', '.join(missing)}")
    return Item(what, True, str(path))


def _commit(path: Optional[Path]) -> Optional[str]:
    """Short commit of the git checkout *path* is in (None when it is not in one)."""
    if path is None:
        return None
    start = path if path.is_dir() else path.parent
    while not start.exists() and start != start.parent:
        start = start.parent
    try:
        out = subprocess.run(["git", "-C", str(start), "rev-parse", "--short=8", "HEAD"],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def full_commit(path: Optional[Path]) -> Optional[str]:
    """Full commit of the git checkout *path* is in (None when it is not in one)."""
    if path is None or not Path(path).exists():
        return None
    try:
        out = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def _python_imports(python: Optional[Path], modules: tuple[str, ...], what: str,
                    config_key: str) -> Item:
    """Can *python* import *modules*? Runs only ``import``; reports the versions."""
    if python is None:
        return Item(what, False, f"not configured (set {config_key})")
    if not Path(python).exists():
        return Item(what, False, f"Python not found: {python}")
    code = ("import importlib, sys\n"
            f"mods = {list(modules)!r}\n"
            "out = []\n"
            "for m in mods:\n"
            "    mod = importlib.import_module(m)\n"
            "    out.append(m + ' ' + str(getattr(mod, '__version__', '?')))\n"
            "print('Python ' + sys.version.split()[0] + '; ' + ', '.join(out))\n")
    try:
        res = subprocess.run([str(python), "-I", "-c", code], capture_output=True, text=True,
                             timeout=_PROBE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return Item(what, False, f"{python}: import check timed out after {_PROBE_TIMEOUT_S} s")
    except OSError as exc:
        return Item(what, False, f"{python}: {exc}")
    if res.returncode != 0:
        last = (res.stderr.strip().splitlines() or ["import failed"])[-1]
        return Item(what, False, f"{python}: {last}")
    return Item(what, True, f"{python}: {res.stdout.strip()}")


def _module(what: str, module: Optional[str]) -> Item:
    if module is None:
        return Item(what, False, "none in AgentiGrid")
    try:
        found = importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        found = False
    return Item(what, found, module if found else f"{module} does not exist")


# ---------------------------------------------------------------------------
# Probes: is it installed here? (look only; never start a simulator)
# ---------------------------------------------------------------------------

def _probe_exago(cfg: AppConfig) -> tuple[list[Item], Optional[str]]:
    from agentigrid.exago_engine.executor import SimulationExecutor

    executor = SimulationExecutor(cfg.exago, cfg.output)
    found: dict[str, Path] = {}
    for app in _EXAGO_APPS:
        try:
            found[app] = executor.resolve_binary(app)
        except FileNotFoundError:
            pass
    items = []
    router_apps = [a for a in _ROUTER_EXAGO_APPS if a in found]
    items.append(Item("pflow / opflow binary (router)", bool(router_apps),
                      ", ".join(str(found[a]) for a in router_apps) if router_apps
                      else f"none in {cfg.exago.binary_dir} (exago.binary_dir or exago.<app>_binary)"))
    others = [a for a in _EXAGO_APPS if a not in _ROUTER_EXAGO_APPS]
    items.append(Item("other applications", any(a in found for a in others),
                      ", ".join(f"{a} {'found' if a in found else 'missing'}" for a in others),
                      required=False))
    first = next(iter(found.values()), None)
    return items, _commit(first.resolve() if first else None)


def _probe_gridkit_phasor(cfg: AppConfig) -> tuple[list[Item], Optional[str]]:
    from agentigrid.gridkit_engine.settings import GridkitSettings

    s = GridkitSettings.from_config(cfg)
    items = [_file("DynamicSimulation binary", s.dynamic_simulation, config_key="gridkit.binary_dir"),
             _file("ContingencyAnalysis binary", s.contingency_analysis, required=False)]
    return items, _commit(s.dynamic_simulation.resolve() if s.dynamic_simulation.exists() else None)


def _probe_gridkit_emt(cfg: AppConfig) -> tuple[list[Item], Optional[str]]:
    exe = cfg.gridkit_emt.transient_simulation
    items = [_file("TransientSimulation binary", exe, config_key="gridkit_emt.binary_dir")]
    return items, _commit(exe.resolve() if exe and exe.exists() else None)


def _probe_paraemt(cfg: AppConfig) -> tuple[list[Item], Optional[str]]:
    p = cfg.paraemt
    needed = ("main_step1_simulation.py", "psutils.py", "Lib_BW.py", "cases", "models")
    items = [_dir("ParaEMT main clone", p.main_dir, "paraemt.main_dir", needed)]
    dev = _dir("ParaEMT Develop clone (bus fault, line trip)", p.develop_dir, "paraemt.develop_dir", needed)
    if dev.ok and "def initialize_bus_fault" not in (p.develop_dir / "psutils.py").read_text(errors="replace"):
        dev = Item(dev.what, False, f"{p.develop_dir}: no initialize_bus_fault in psutils.py (not Develop?)")
    items.append(Item(dev.what, dev.ok, dev.detail, required=False))
    items.append(_python_imports(p.python, ("numpy", "numba", "pandas", "scipy", "xlrd"),
                                 "ParaEMT Python environment", "paraemt.python"))
    if items[0].ok:
        cases = sorted(c.name for c in (p.main_dir / "cases").glob("pfd_*.json"))
        items.append(Item("shipped cases", bool(cases), ", ".join(cases) or "none", required=False))
    commit = _commit(p.main_dir) if items[0].ok else None
    if commit and dev.ok:
        commit = f"{commit} (main), {_commit(p.develop_dir)} (Develop)"
    return items, commit


def _probe_typhoon(cfg: AppConfig) -> tuple[list[Item], Optional[str]]:
    from agentigrid.hil_engine.settings import HilSettings

    s = HilSettings.from_config(cfg, model=cfg.hil.model)
    items = [_dir("Typhoon HIL Control Center", s.typhoon_dir, "hil.typhoon_dir"),
             _file("THCC executable", s.thcc_executable, config_key="hil.typhoon_dir")]
    model = cfg.hil.model
    items.append(Item("default model (hil.model)", bool(model and model.exists()),
                      str(model) if model else "none (router: hil.cases_dir or a .tse path in the goal)", required=False))
    return items, None


def _probe_dpsim(cfg: AppConfig) -> tuple[list[Item], Optional[str]]:
    return [_python_imports(cfg.dpsim.python, ("dpsimpy",), "dpsimpy (DPsim Python package)",
                            "dpsim.python")], None


# ---------------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------------

BACKENDS: tuple[Backend, ...] = (
    Backend(
        key="exago", name="ExaGO",
        domain="steady state",
        studies=("AC power flow (PFLOW)", "AC optimal power flow (OPFLOW)",
                 "security-constrained OPF (SCOPFLOW)", "multi-period OPF (TCOPFLOW)",
                 "stochastic OPF (SOPFLOW)", "DC OPF (DCOPFLOW)"),
        events=("case changes before a solve: branch / generator / load status and values",),
        case_input="MATPOWER .m",
        results_output="solver text output; solved case as MATPOWER .m (opflowout.m / pflowout.m)",
        time_step="none (steady state)",
        synonyms="steady state, power flow, load flow, ACPF, OPF, optimal power flow, ExaGO",
        config_section="exago",
        engine="agentigrid.exago_engine", parsers="agentigrid.exago_parsers",
        adapter="agentigrid.router_engine.adapters.exago",
        notes=("The router runs pflow and opflow; the other applications run with --tool exago.",
               "Its steady states (S0, S1, ...) are the starting points of GridKit phasor and HIL."),
        probe=_probe_exago),
    Backend(
        key="gridkit_phasor", name="GridKit phasor",
        domain="phasor dynamics",
        studies=("transient stability (DynamicSimulation)", "fault screens (ContingencyAnalysis)"),
        events=("balanced bus fault to ground, applied and cleared",),
        case_input="GridKit JSON: .case.json + .state.json + study (solver) .json",
        results_output="one CSV of monitored variables per run",
        time_step="adaptive (IDA)",
        synonyms="transient stability, dynamic simulation, phasor, RMS simulation, GridKit",
        config_section="gridkit",
        engine="agentigrid.gridkit_engine", parsers="agentigrid.gridkit_parsers",
        adapter="agentigrid.router_engine.adapters.gridkit",
        notes=("Can start from the latest ExaGO steady state (from_exago).",),
        probe=_probe_gridkit_phasor),
    Backend(
        key="gridkit_emt", name="GridKit EMT",
        domain="EMT",
        studies=("electromagnetic transient simulation (TransientSimulation)",),
        events=("Switch devices of the case opened / closed per phase at set times "
                "(no fault, trip or step event of its own)",),
        case_input="GridKit JSON: .case.json + .state.json + study .json (events inside the study file)",
        results_output="one CSV of monitored variables per run",
        time_step="adaptive (IDA), or fixed (dt_fixed)",
        synonyms="EMT, electromagnetic transient, waveform, GridKit EMT, TransientSimulation",
        config_section="gridkit_emt",
        engine="agentigrid.gridkit_emt_engine", parsers="agentigrid.gridkit_emt_parsers",
        adapter="agentigrid.router_engine.adapters.gridkit_emt",
        notes=("EMT code is on GridKit branches (lukel/emt-*), not on GridKit develop.",),
        probe=_probe_gridkit_emt),
    Backend(
        key="paraemt", name="ParaEMT",
        domain="EMT",
        studies=("electromagnetic transient simulation from its own power flow",),
        events=("generator trip (main)", "exciter or governor reference step (main)",
                "bus fault, 11 types, fault resistance in ohm (Develop)",
                "line trip with a bus fault (Develop)"),
        case_input="power-flow JSON (cases/pfd_*.json, from PSS/E .raw) + dynamic data workbook "
                   "(models/*_psse/*.xls)",
        results_output="pickle (.pkl) of the run, turned into CSVs by device type "
                       "(emt_3phaseV.csv, emt_x.csv, emt_xibr.csv, emt_x_load.csv)",
        time_step="fixed (default 50 us)",
        synonyms="EMT, electromagnetic transient, waveform, ParaEMT",
        config_section="paraemt",
        engine="agentigrid.paraemt_engine", parsers="agentigrid.paraemt_parsers",
        adapter="agentigrid.router_engine.adapters.paraemt",
        notes=("No command line: case and event are variables in main_step1_simulation.py; "
               "AgentiGrid runs it through paraemt_engine/wrapper/run_paraemt.py in ParaEMT's own "
               "Python environment.",
               "Events are chosen by array position, not bus number.",
               "Bus faults exist only on the Develop branch."),
        probe=_probe_paraemt),
    Backend(
        key="typhoon_hil", name="Typhoon HIL",
        domain="real-time HIL",
        studies=("switching studies on the virtual HIL, compared with ExaGO steady states",
                 "watching a running HIL simulation"),
        events=("tie switch open/close", "SCADA inputs at set times (watch scenario)"),
        case_input="Typhoon schematic .tse (compiled to .cpd)",
        results_output="bus voltage readings (magnitude, angle) read live through the HIL API",
        time_step="real time (model execution rate, e.g. 400 us)",
        synonyms="hardware in the loop, HIL, Typhoon, real-time simulator, the hardware",
        config_section="hil",
        engine="agentigrid.hil_engine", parsers="agentigrid.hil_engine.network",
        adapter="agentigrid.router_engine.adapters.hil",
        notes=("The scan does not start THCC; a session starts it headless when needed.",),
        probe=_probe_typhoon),
    Backend(
        key="dpsim", name="DPsim",
        domain="EMT, dynamic phasor and power flow",
        studies=("as documented by DPsim; not checked on this machine",),
        events=(),
        case_input="folder of CIM / CGMES .xml files",
        results_output="CSV logs",
        time_step="fixed",
        synonyms="DPsim, dynamic phasor",
        config_section="dpsim",
        engine="agentigrid.dpsim_engine", parsers="agentigrid.dpsim_parsers",
        adapter="agentigrid.router_engine.adapters.dpsim",
        notes=("Structure only: engine, parser and adapter exist, but no event is wired and it is "
               "not used for study runs.",),
        probe=_probe_dpsim),
)

_BY_KEY = {b.key: b for b in BACKENDS}


def get(key: str) -> Backend:
    return _BY_KEY[key]


# ---------------------------------------------------------------------------
# The scan
# ---------------------------------------------------------------------------

def scan_one(backend: Backend, cfg: AppConfig) -> BackendStatus:
    try:
        install, commit = backend.probe(cfg)
    except Exception as exc:                         # noqa: BLE001 - one broken probe must not hide the rest
        install, commit = [Item("install check", False, f"{type(exc).__name__}: {exc}")], None
    integration = [_module("engine", backend.engine), _module("parsers", backend.parsers),
                   _module("router adapter", backend.adapter)]
    installed = all(i.ok for i in install if i.required)
    integrated = all(i.ok for i in integration)
    status = AVAILABLE if installed and integrated else NOT_INTEGRATED if installed else NOT_INSTALLED
    return BackendStatus(backend.key, backend.name, status, tuple(install), tuple(integration), commit)


def scan(cfg: AppConfig, keys: Optional[list[str]] = None) -> list[BackendStatus]:
    """Scan every backend (or those in *keys*), in registry order."""
    chosen = BACKENDS if keys is None else tuple(get(k) for k in keys)
    return [scan_one(b, cfg) for b in chosen]


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

def format_report(results: list[BackendStatus], details: bool = True) -> str:
    """Plain-text availability report: one table row per backend, then the details."""
    rows = [("Backend", "Domain", "Status", "Commit")]
    rows += [(r.name, get(r.key).domain, r.status, r.commit or "-") for r in results]
    widths = [max(len(row[i]) for row in rows) for i in range(4)]
    line = "  ".join("-" * w for w in widths)
    out = ["AgentiGrid backends", line]
    for n, row in enumerate(rows):
        out.append("  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip())
        if n == 0:
            out.append(line)
    out.append(line)
    if not details:
        return "\n".join(out)
    for r in results:
        out += ["", f"{r.name}: {r.status}"]
        for title, items in (("installed", r.install), ("AgentiGrid", r.integration)):
            for i in items:
                mark = "ok " if i.ok else ("-- " if not i.required else "NO ")
                out.append(f"  [{mark}] {title}: {i.what}: {i.detail}")
    return "\n".join(out)


def report_dict(results: list[BackendStatus]) -> list[dict]:
    """Registry description plus scan result per backend (JSON-ready)."""
    out = []
    for r in results:
        d = get(r.key).describe()
        d.update(status=r.status, commit=r.commit, reasons=r.reasons(),
                 install=[asdict(i) for i in r.install],
                 integration=[asdict(i) for i in r.integration])
        out.append(d)
    return out


def report_json(results: list[BackendStatus]) -> str:
    return json.dumps(report_dict(results), indent=2)
