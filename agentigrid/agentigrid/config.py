"""YAML configuration loading, merging, and validation for AgentiGrid."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Optional

import yaml

from agentigrid.gridkit_engine.criteria import DAMPING_METHODS

logger = logging.getLogger("agentigrid.config")

# ---------------------------------------------------------------------------
# Default values (mirrors configs/default_config.yaml)
# ---------------------------------------------------------------------------

DEFAULTS: dict[str, Any] = {
    "exago": {
        "binary_dir": "./applications/exago",
        "opflow_binary": None,
        "scopflow_binary": None,
        "tcopflow_binary": None,
        "sopflow_binary": None,
        "dcopflow_binary": None,
        "pflow_binary": None,
        "env_script": None,
        "timeout": 600,
        "mpi_np": 1,
        "save_solutions": "best",
        "cases_dir": None,
    },
    "data": {
        "data_dir": "./data/exago",
    },
    "llm": {
        "backend": "anthropic",
        "model": "claude-sonnet-4-20250514",
        "api_key_env": "ANTHROPIC_API_KEY",
        "openai_base_url": None,
        "ollama_host": "http://localhost:11434",
        "ollama_cloud_host": None,
        "temperature": None,          # null: no temperature is sent
        "max_tokens": 4096,
        "reasoning_effort": None,    # null: nothing is sent (provider default)
        "retry": {
            "max_retries": 5,                       # transient API errors (5xx, timeouts, connection, 429 rate limit)
            "backoff_s": [10, 30, 60, 120, 240],    # wait before retry 1, 2, ...; the last value repeats
        },
    },
    "search": {
        "max_iterations": 20,
        "default_mode": "accumulative",
        "base_case": None,
        "gic_file": None,
        "ctgc_file": None,
        "pload_profile": None,
        "qload_profile": None,
        "wind_profile": None,
        "tcopflow_duration": 1.0,
        "tcopflow_dT": 60.0,
        "tcopflow_iscoupling": 1,
        "scenario_file": None,
        "sopflow_solver": "IPOPT",
        "sopflow_iscoupling": 0,
        "sopflow_curtailable_wind_base": True,
        "application": "opflow",
        "search_mode": "standard",
        "concurrent_pflow": False,
        "max_variants": 8,
        "sweep_max_workers": 0,
        "sweep_llm_top_n": 25,
        "sweep_full_table_threshold": 250,
        "contingency_max_count": 500,
        "benchmark_opflow": False,
        "boundary_initial_mw": 50.0,
        "boundary_max_mw": 2000.0,
        "boundary_tol_mw": 1.0,
        "boundary_max_probes": 24,
        "boundary_gen_q_frac": 0.4,
        "boundary_power_factor_default": "system_average",
        "added_gen_cost_strategy": "median_existing",
        "added_gen_dispatchable_default": False,
        "switched_load_mw": 100.0,
        "load_factor": None,
        "relief_tap_steps": [0.90, 0.95, 1.00, 1.05, 1.10],
        "relief_curtail_tol_mw": 1.0,
        "relief_shed_max_fraction": 0.10,
        "relief_shed_max_depth": 3,
        "relief_max_solves": 2000,
        "reserve_max_solves": 4000,
    },
    "output": {
        "workdir": "./workdir",
        "logs_dir": "./logs",
        "save_journal": True,
        "journal_format": "json",
        "save_modified_files": True,
        "verbose": False,
    },
    "report": {
        "cost_min_top_k": 10,
        "near_optimal_abs_tol": 5.0,
        "network_summary_max_generators": 40,
    },
    "gridkit": {
        "binary_dir": "./applications/gridkit",
        "dynamicsimulation_binary": None,
        "cases_dir": None,
        "timeout": 600,
        "threads": 1,
        "damping_in_verdict": True,
        "damping_method": "peak",
        "final_voltage_window_s": 0.0,
        "final_voltage_margin_pu": 0.0,
        "short_circuit_info": False,
        "weak_bus_percentile": 5.0,
        "final_voltage_pre_fault_delta_pu": 0.0,
        "study": {
            "tmax": 15.0,
            "dt_monitor": 0.01,
            "rel_tol": 1.0e-7,
            "abs_tol": 1.0e-9,
            "dt_fixed": 0.0,
            "max_steps": 0,
            "max_order": 5,
        },
        "fault": {
            "start": 1.0,
        },
    },
    "hil": {
        "typhoon_dir": "/opt/typhoon/typhoon_hil_control_center_2026.3",
        "model": None,
        "compiled_model": None,
        "device": "HIL602+",
        "configuration_id": "2",
        "t_exec": 400.0e-6,
        "settle_s": 5.0,
        "read_samples": 20,
        "read_interval_s": 0.25,
        "tol_pct": 0.05,
        "tol_deg": 0.15,
        "rest_state": "meshed",
        "close_started_thcc": True,
        "startup_timeout": 300,
        "cases_dir": None,
    },
    # EMT backends (router tools): paths from the user's config only (null = not configured),
    # then the run settings. No path is searched for or guessed.
    "gridkit_emt": {
        "binary_dir": None,
        "transientsimulation_binary": None,
        "cases_dir": None,
        "timeout": 3600,
        "workers": 1,
        "threads": 1,
        "tmax": 5.0,
        "dt_monitor": 5.0e-4,
        "rel_tol": 1.0e-4,
        "abs_tol": None,
    },
    "paraemt": {
        "main_dir": None,
        "develop_dir": None,
        "python": None,
        "timeout": 3600,
        "workers": 2,
        "ts": 5.0e-5,
        "ds_rate": 10,
        "tmax": 5.0,
    },
    "dpsim": {
        "python": None,
        "cases_dir": None,
        "timeout": 1800,
        "workers": 1,
        "domain": "EMT",
        "ts": 5.0e-5,
        "tmax": 1.0,
    },
}

SAVE_SOLUTIONS = ("all", "best", "newest", "none")

# ---------------------------------------------------------------------------
# Frozen dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExagoConfig:
    binary_dir: Path
    opflow_binary: Optional[Path]
    scopflow_binary: Optional[Path]
    tcopflow_binary: Optional[Path]
    sopflow_binary: Optional[Path]
    dcopflow_binary: Optional[Path]
    pflow_binary: Optional[Path]
    env_script: Optional[Path]
    timeout: int
    mpi_np: int = 1
    # Solved cases written by OPFLOW/PFLOW (opflowout.m / pflowout.m): "all" keeps
    # every one; "best" / "newest" keep one per multi-solve action (the best, else
    # the most recent / the most recent); single solves are always kept; "none"
    # writes none.
    save_solutions: str = "best"
    cases_dir: Optional[Path] = None   # router: folder of MATPOWER .m cases the LLM may choose from


@dataclass(frozen=True)
class DataConfig:
    data_dir: Path


@dataclass(frozen=True)
class RetryConfig:
    """Retries of transient LLM API errors (agentigrid.backends.retry)."""

    max_retries: int = 5
    backoff_s: tuple[float, ...] = (10.0, 30.0, 60.0, 120.0, 240.0)

    def wait_s(self, retry_index: int) -> float:
        """Seconds to wait before retry *retry_index* (0-based); the last value repeats."""
        if not self.backoff_s:
            return 0.0
        return float(self.backoff_s[min(retry_index, len(self.backoff_s) - 1)])


@dataclass(frozen=True)
class LLMConfig:
    backend: str
    model: str
    api_key_env: str
    openai_base_url: Optional[str]
    ollama_host: str
    ollama_cloud_host: Optional[str]
    temperature: Optional[float]          # None: the parameter is not sent
    max_tokens: int
    # Sent as reasoning_effort (OpenAI-compatible, incl. Gemini) or think (Ollama);
    # None: nothing is sent and the provider default applies.
    reasoning_effort: Optional[str] = None
    retry: RetryConfig = field(default_factory=RetryConfig)


@dataclass(frozen=True)
class SearchConfig:
    max_iterations: int
    default_mode: str
    base_case: Optional[Path]
    gic_file: Optional[Path]
    application: str
    search_mode: str = "standard"  # "standard" or "stress_test"
    ctgc_file: Optional[Path] = None  # Contingency file for SCOPFLOW
    pload_profile: Optional[Path] = None  # Active load profile for TCOPFLOW
    qload_profile: Optional[Path] = None  # Reactive load profile for TCOPFLOW
    wind_profile: Optional[Path] = None  # Wind generation profile for TCOPFLOW
    tcopflow_duration: float = 1.0  # Duration in hours for TCOPFLOW
    tcopflow_dT: float = 60.0  # Time-step in minutes for TCOPFLOW
    tcopflow_iscoupling: int = 1  # Ramp coupling (0=off, 1=on) for TCOPFLOW
    scenario_file: Optional[Path] = None  # Wind scenario CSV for SOPFLOW
    sopflow_solver: str = "IPOPT"  # Solver for SOPFLOW: IPOPT or EMPAR
    sopflow_iscoupling: int = 0  # Coupling between first/second stage (0=off, 1=on) for SOPFLOW
    # REVIEW (Slaven sign-off): base-case wind modeling decision. Wind generators in
    # case_ACTIVSg200 ship as must-run (Pmin=Pmax=nameplate); scenarios with wind
    # availability below nameplate are then infeasible in the second stage. Wind is
    # physically curtailable, so for SOPFLOW we lower each wind generator's Pmin to 0
    # (Pmax unchanged) before the base solve. Default on; set false to keep the raw
    # must-run bounds.
    sopflow_curtailable_wind_base: bool = True
    benchmark_opflow: bool = False  # Run OPFLOW benchmark after PFLOW search
    concurrent_pflow: bool = False  # Enable concurrent explore/select for PFLOW
    max_variants: int = 8  # Max variants per explore action (range: 2-16)
    sweep_max_workers: int = 0  # Max concurrent solves for OPFLOW sweep; 0 = auto = min(cpu_count, 16)
    sweep_llm_top_n: int = 25  # Top-N feasible buses ranked by primary objective in summarized LLM view
    sweep_full_table_threshold: int = 250  # Candidate count above which LLM view switches to summary; 0 = always summarize
    contingency_max_count: int = 500  # Runaway guard: max enumerated contingencies per screen (N-2 blowup protection)
    # Boundary (hosting-capacity) search — per-candidate bisection on injection magnitude (OPFLOW only)
    boundary_initial_mw: float = 50.0  # Initial probe / exponential-bracketing start (MW)
    boundary_max_mw: float = 2000.0  # Bracketing cap; if still feasible at cap, report >= cap (MW)
    boundary_tol_mw: float = 1.0  # Bisection stops when the feasible/infeasible gap is below this (MW)
    boundary_max_probes: int = 24  # Max OPFLOW solves per candidate bisection
    boundary_gen_q_frac: float = 0.4  # Generator reactive band as fraction of ΔP (Qmin/Qmax = ∓frac·ΔP)
    boundary_power_factor_default: str = "system_average"  # Load PF: "system_average" | <0..1> | "unity"
    # Added-generator economics (C2) — dispatchable sweeps for min-cost siting
    added_gen_cost_strategy: str = "median_existing"  # "median_existing" (mid-merit) | "explicit"
    added_gen_dispatchable_default: bool = False  # Default mode for add_generator_at_bus sweeps (False = fixed injection)
    # Custom sweep metric (C3) — prompt-15 switched-in load block size
    switched_load_mw: float = 100.0  # MW load block switched in at a candidate bus for max_delta_v
    load_factor: Optional[float] = None  # Session-level load scaling factor (PFLOW only)
    # Contingency relief (C.7) — bounds for the per-failure relief-measure search
    relief_tap_steps: list = field(default_factory=lambda: [0.90, 0.95, 1.00, 1.05, 1.10])  # transformer tap ratios tried
    relief_curtail_tol_mw: float = 1.0  # Load-curtailment bisection stops below this MW gap
    relief_shed_max_fraction: float = 0.10  # Max share of each bus's load that relief may shed
    relief_shed_max_depth: int = 3  # Load shedding grows tier by tier around the outage up to this depth
    relief_max_solves: int = 2000  # Total relief solves budget across all failed contingencies
    # Reserve minimization (C.8-revised Path A) — solve budget for the greedy de-commitment search
    reserve_max_solves: int = 4000  # Total OPF solves budget across the greedy reserve-minimization pass


@dataclass(frozen=True)
class OutputConfig:
    workdir: Path
    logs_dir: Path
    save_journal: bool
    journal_format: str
    save_modified_files: bool
    verbose: bool


@dataclass(frozen=True)
class ReportConfig:
    cost_min_top_k: int = 10        # Top-K cheapest buses shown in cost-min sweep ranking
    near_optimal_abs_tol: float = 5.0  # $/h threshold below which top candidates are equivalently optimal
    network_summary_max_generators: int = 40  # max generators listed in the
        # network summary sent to the LLM; larger networks truncate to the
        # top-N by Pmax. Bounds system-prompt size at scale.


@dataclass(frozen=True)
class GridkitStudyConfig:
    """Keys written one-to-one into GridKit's solver .json
    (GridKit/application/PhasorDynamics/README.md)."""

    tmax: float = 15.0          # simulation length, s (PJM M-14B G.2.2: 10-15 s)
    dt_monitor: float = 0.01    # recording interval, s
    rel_tol: float = 1.0e-7
    abs_tol: float = 1.0e-9
    dt_fixed: float = 0.0       # 0 = adaptive time step
    max_steps: int = 0          # 0 = IDA default, negative = unlimited
    max_order: int = 5          # IDA method order, 1-5

    def solver_options(self) -> dict[str, Any]:
        """Solver keys other than tmax/dt_monitor (those are set per run)."""
        return {f.name: getattr(self, f.name) for f in fields(self)
                if f.name not in ("tmax", "dt_monitor")}


@dataclass(frozen=True)
class GridkitFaultConfig:
    start: float = 1.0          # fault_on time, s, when the goal gives none


@dataclass(frozen=True)
class GridkitConfig:
    binary_dir: Path = Path("./applications/gridkit")
    dynamicsimulation_binary: Optional[Path] = None   # defaults to {binary_dir}/DynamicSimulation
    cases_dir: Optional[Path] = None   # router: folder of .case.json cases the LLM may choose from
    timeout: float = 600        # seconds per GridKit run
    threads: Optional[int] = 1  # OPENBLAS/OMP_NUM_THREADS per run; None = leave the environment as is
    damping_in_verdict: bool = True   # False: damping is reported as "info", outside the verdict
    damping_method: str = "peak"      # "modal": robust matrix pencil instead of the peak method
    final_voltage_window_s: float = 0.0    # > 0: final voltage = mean of the last window_s seconds
    final_voltage_margin_pu: float = 0.0   # > 0: final-voltage band widened by this (e.g. 1e-5)
    short_circuit_info: bool = False       # true: report Ssc of the faulted buses (information only)
    weak_bus_percentile: float = 5.0       # weak bus = weakest p % of the buses at the same voltage
    final_voltage_pre_fault_delta_pu: float = 0.0   # > 0: final voltage relative to the pre-fault value (e.g. 1e-3)
    study: GridkitStudyConfig = field(default_factory=GridkitStudyConfig)
    fault: GridkitFaultConfig = field(default_factory=GridkitFaultConfig)


@dataclass(frozen=True)
class HilConfig:
    """Typhoon HIL (virtual HIL) for hardware-in-the-loop switching studies."""

    typhoon_dir: Path = Path("/opt/typhoon/typhoon_hil_control_center_2026.3")
    model: Optional[Path] = None            # Typhoon schematic (.tse); the CLI case argument wins
    compiled_model: Optional[Path] = None   # .cpd; defaults to "<model> Target files/<model>.cpd"
    device: str = "HIL602+"                 # virtual device the model is compiled for
    configuration_id: str = "2"
    t_exec: float = 400.0e-6                # model's signal-processing execution rate, s
    settle_s: float = 5.0                   # wait after a start or a switch command, s
    read_samples: int = 20                  # readings averaged per bus (20 x 0.25 s = 5 s window)
    read_interval_s: float = 0.25
    tol_pct: float = 0.05                   # ExaGO vs HIL, magnitude (TLM coupling gap, step 3b)
    tol_deg: float = 0.15                   # ExaGO vs HIL, angle
    rest_state: str = "meshed"              # state the simulation is left in: meshed | radial | stopped
    close_started_thcc: bool = True         # close a THCC this session started
    startup_timeout: float = 300            # s to wait for THCC to answer
    cases_dir: Optional[Path] = None        # router: folder of .tse models the LLM may choose from


@dataclass(frozen=True)
class GridkitEmtConfig:
    """GridKit EMT build (TransientSimulation) and how AgentiGrid runs it."""

    binary_dir: Optional[Path] = None                     # e.g. <GridKit>/build/application/EMT
    transientsimulation_binary: Optional[Path] = None     # defaults to {binary_dir}/TransientSimulation
    cases_dir: Optional[Path] = None                      # router: folder of study .solver.json files
    timeout: float = 3600                                 # s per run
    workers: int = 1                                      # runs at once
    threads: Optional[int] = 1                            # OMP/BLAS threads per run (None: leave as is)
    tmax: float = 5.0                                     # run length when the goal gives none, s
    dt_monitor: float = 5.0e-4                            # recording interval, s
    rel_tol: float = 1.0e-4                               # IDA relative tolerance (<= 1e-3 for studies)
    abs_tol: Optional[float] = None                       # None: GridKit's default

    @property
    def transient_simulation(self) -> Optional[Path]:
        if self.transientsimulation_binary:
            return self.transientsimulation_binary
        return self.binary_dir / "TransientSimulation" if self.binary_dir else None


@dataclass(frozen=True)
class ParaemtConfig:
    """ParaEMT clones, the Python that runs them (ParaEMT's own venv), and run settings."""

    main_dir: Optional[Path] = None         # ParaEMT main (gen trip, exciter/governor step)
    develop_dir: Optional[Path] = None      # ParaEMT Develop (bus fault, line trip)
    python: Optional[Path] = None           # ParaEMT's own venv Python, e.g. <main_dir>/.venv/bin/python
    timeout: float = 3600                   # s per run
    workers: int = 2                        # runs at once (one process each)
    ts: float = 5.0e-5                      # time step, s
    ds_rate: int = 10                       # results kept every ds_rate steps
    tmax: float = 5.0                       # run length when the goal gives none, s


@dataclass(frozen=True)
class DpsimConfig:
    """DPsim (Python package dpsimpy): the Python that has it, and run settings."""

    python: Optional[Path] = None
    cases_dir: Optional[Path] = None        # router: folder of CIM case folders (each with .xml files)
    timeout: float = 1800                   # s per run
    workers: int = 1
    domain: str = "EMT"                     # EMT | DP (dynamic phasor) | SP (static phasor)
    ts: float = 5.0e-5                      # time step, s
    tmax: float = 1.0                       # run length when the goal gives none, s


@dataclass(frozen=True)
class AppConfig:
    """Top-level immutable configuration for AgentiGrid."""

    exago: ExagoConfig
    data: DataConfig
    llm: LLMConfig
    search: SearchConfig
    output: OutputConfig
    report: ReportConfig = field(default_factory=ReportConfig)
    gridkit: GridkitConfig = field(default_factory=GridkitConfig)
    hil: HilConfig = field(default_factory=HilConfig)
    gridkit_emt: GridkitEmtConfig = field(default_factory=GridkitEmtConfig)
    paraemt: ParaemtConfig = field(default_factory=ParaemtConfig)
    dpsim: DpsimConfig = field(default_factory=DpsimConfig)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_ENV_VAR_RE = re.compile(r"\$\{(\w+)\}")


def _expand_env_vars(value: Any) -> Any:
    """Expand ${VAR} references in string values."""
    if not isinstance(value, str):
        return value
    return _ENV_VAR_RE.sub(lambda m: os.environ.get(m.group(1), m.group(0)), value)


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into *base*, returning a new dict."""
    merged = dict(base)
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def _resolve_path(value: Any, root: Path) -> Optional[Path]:
    """Resolve a path relative to *root*, or return None."""
    if value is None:
        return None
    p = Path(_expand_env_vars(str(value)))
    if not p.is_absolute():
        p = root / p
    return p.resolve()


def _build_section(cls: type, raw: dict, root: Path, path_fields: set[str]) -> Any:
    """Instantiate a frozen dataclass section, resolving paths."""
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        val = raw.get(f.name)
        val = _expand_env_vars(val)
        if f.name in path_fields:
            val = _resolve_path(val, root)
        kwargs[f.name] = val
    return cls(**kwargs)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def get_default_config_path() -> Path:
    """Retrieve the default configuration path."""
    config_dir = os.environ.get("AGENTIGRID_CONFIG_DIR", "configs")
    return Path(config_dir) / "default_config.yaml"


def load_config(
    path: Path | str | None = None,
    cli_overrides: dict[str, Any] | None = None,
) -> AppConfig:
    """Load configuration from a YAML file, merge with defaults and CLI overrides.

    Args:
        path: Path to the YAML config file. If *None*, only defaults are used.
        cli_overrides: Flat dict of CLI overrides. Keys use dot notation
            (e.g. ``"llm.backend"``).

    Returns:
        A frozen :class:`AppConfig` instance.
    """
    raw: dict[str, Any] = {}
    # Resolve relative paths against cwd (where the user invokes the tool),
    # not the config file's parent — the default YAML values like
    # "./applications/exago" are written relative to the project root.
    config_root = Path.cwd()

    if path is not None:
        path = Path(path)
        if path.exists():
            with open(path) as fh:
                raw = yaml.safe_load(fh) or {}
            logger.debug("Loaded config from %s", path)
        else:
            logger.warning("Config file not found: %s — using defaults", path)

    # Merge: defaults <- file <- CLI overrides
    merged = _deep_merge(DEFAULTS, raw)

    if cli_overrides:
        for dotted_key, value in cli_overrides.items():
            parts = dotted_key.split(".")
            target = merged
            for part in parts[:-1]:
                target = target.setdefault(part, {})
            target[parts[-1]] = value
        logger.debug("Applied CLI overrides: %s", cli_overrides)

    # Build frozen dataclass sections
    exago_path_fields = {
        "binary_dir", "opflow_binary", "scopflow_binary", "tcopflow_binary",
        "sopflow_binary", "dcopflow_binary", "pflow_binary", "env_script", "cases_dir",
    }
    exago = _build_section(ExagoConfig, merged["exago"], config_root, exago_path_fields)

    data = _build_section(DataConfig, merged["data"], config_root, {"data_dir"})

    llm_raw = dict(merged["llm"])
    llm = replace(_build_section(LLMConfig, {k: v for k, v in llm_raw.items() if k != "retry"},
                                 config_root, set()),
                  retry=_build_retry(llm_raw.get("retry")))

    search_path_fields = {"base_case", "gic_file", "ctgc_file", "pload_profile", "qload_profile", "wind_profile", "scenario_file"}
    search = _build_section(SearchConfig, merged["search"], config_root, search_path_fields)

    output = _build_section(OutputConfig, merged["output"], config_root, {"workdir", "logs_dir"})

    report = _build_section(ReportConfig, merged.get("report", {}), config_root, set())

    gridkit = _build_gridkit(merged["gridkit"], config_root)

    hil_raw = merged.get("hil") or {}
    unknown = set(hil_raw) - {f.name for f in fields(HilConfig)}
    if unknown:
        logger.warning("Unknown key(s) in hil config: %s (ignored)", sorted(unknown))
    hil = _build_section(HilConfig, {**DEFAULTS["hil"], **hil_raw}, config_root,
                         {"typhoon_dir", "model", "compiled_model", "cases_dir"})

    gridkit_emt = _build_paths_section("gridkit_emt", GridkitEmtConfig, merged, config_root)
    paraemt = _build_paths_section("paraemt", ParaemtConfig, merged, config_root)
    dpsim = _build_paths_section("dpsim", DpsimConfig, merged, config_root)

    cfg = AppConfig(exago=exago, data=data, llm=llm, search=search, output=output, report=report,
                    gridkit=gridkit, hil=hil, gridkit_emt=gridkit_emt, paraemt=paraemt, dpsim=dpsim)

    _validate(cfg)
    return cfg


_SECTION_PATHS = {"gridkit_emt": {"binary_dir", "transientsimulation_binary", "cases_dir"},
                  "paraemt": {"main_dir", "develop_dir", "python"},
                  "dpsim": {"python", "cases_dir"}}


def _build_paths_section(name: str, cls: type, merged: dict, root: Path) -> Any:
    """An EMT backend section (gridkit_emt, paraemt, dpsim): its paths, then its settings."""
    raw = merged.get(name) or {}
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        logger.warning("Unknown key(s) in %s config: %s (ignored)", name, sorted(unknown))
    # A venv's bin/python is a symlink: keep it as written (absolute), never resolve it,
    # or the system Python would be used instead of the venv.
    section = _build_section(cls, {**DEFAULTS[name], **raw}, root, _SECTION_PATHS[name] - {"python"})
    if "python" in known and section.python is not None:
        py = Path(_expand_env_vars(str(section.python))).expanduser()
        section = replace(section, python=py if py.is_absolute() else root / py)
    return section


def _build_gridkit(raw: dict, root: Path) -> GridkitConfig:
    """Build the ``gridkit:`` section. GridKit ignores unknown solver keys
    without a word, so unknown keys here are warned about, not dropped silently."""
    nested = {"study": GridkitStudyConfig, "fault": GridkitFaultConfig}
    for name, cls in [("gridkit", GridkitConfig), *nested.items()]:
        section = raw if name == "gridkit" else raw.get(name) or {}
        unknown = set(section) - {f.name for f in fields(cls)}
        if unknown:
            logger.warning("Unknown key(s) in gridkit config %s: %s (ignored)",
                           "" if name == "gridkit" else f"section '{name}'", sorted(unknown))
    flat = {k: v for k, v in raw.items() if k not in nested}
    base = _build_section(
        GridkitConfig, flat, root, {"binary_dir", "dynamicsimulation_binary", "cases_dir"},
    )
    # An empty "study:" line in YAML is null, which would replace the defaults.
    parts = {name: _build_section(cls, {**DEFAULTS["gridkit"][name], **(raw.get(name) or {})},
                                  root, set())
             for name, cls in nested.items()}
    return GridkitConfig(binary_dir=base.binary_dir,
                         dynamicsimulation_binary=base.dynamicsimulation_binary,
                         cases_dir=base.cases_dir,
                         timeout=base.timeout, threads=base.threads,
                         damping_in_verdict=bool(base.damping_in_verdict),
                         damping_method=str(base.damping_method),
                         final_voltage_window_s=float(base.final_voltage_window_s),
                         final_voltage_margin_pu=float(base.final_voltage_margin_pu),
                         short_circuit_info=bool(base.short_circuit_info),
                         weak_bus_percentile=float(base.weak_bus_percentile),
                         final_voltage_pre_fault_delta_pu=float(base.final_voltage_pre_fault_delta_pu), **parts)


def _build_retry(raw: Optional[dict]) -> RetryConfig:
    """The ``llm.retry`` section; an empty or null section keeps the defaults."""
    base = DEFAULTS["llm"]["retry"]
    raw = {**base, **(raw or {})}
    unknown = set(raw) - {f.name for f in fields(RetryConfig)}
    if unknown:
        logger.warning("Unknown key(s) in llm.retry: %s (ignored)", sorted(unknown))
    backoff = raw.get("backoff_s")
    if backoff is None:
        backoff = base["backoff_s"]
    elif not isinstance(backoff, (list, tuple)):
        backoff = [backoff]
    return RetryConfig(max_retries=max(0, int(raw.get("max_retries") or 0)),
                       backoff_s=tuple(float(b) for b in backoff))


def _validate(cfg: AppConfig) -> None:
    """Emit warnings for missing paths; does not raise."""
    if not cfg.exago.binary_dir.exists():
        logger.warning(
            "ExaGO binary_dir does not exist: %s (binaries may not be available)",
            cfg.exago.binary_dir,
        )
    if not cfg.data.data_dir.exists():
        logger.warning("Data directory does not exist: %s", cfg.data.data_dir)

    if cfg.exago.save_solutions not in SAVE_SOLUTIONS:
        logger.warning("Unknown exago.save_solutions '%s' (expected one of %s)",
                       cfg.exago.save_solutions, SAVE_SOLUTIONS)

    valid_backends = {"openai", "anthropic", "ollama", "ollama-cloud"}
    if cfg.llm.backend not in valid_backends:
        logger.warning("Unknown LLM backend '%s' (expected one of %s)", cfg.llm.backend, valid_backends)

    valid_apps = {"opflow", "scopflow", "tcopflow", "sopflow", "dcopflow", "pflow"}
    if cfg.search.application not in valid_apps:
        logger.warning("Unknown application '%s' (expected one of %s)", cfg.search.application, valid_apps)

    valid_modes = {"accumulative", "fresh"}
    if cfg.search.default_mode not in valid_modes:
        logger.warning("Unknown mode '%s' (expected one of %s)", cfg.search.default_mode, valid_modes)

    valid_search_modes = {"standard", "stress_test"}
    if cfg.search.search_mode not in valid_search_modes:
        logger.warning(
            "Unknown search_mode '%s' (expected one of %s)",
            cfg.search.search_mode, valid_search_modes,
        )

    if cfg.search.application == "scopflow" and cfg.search.ctgc_file is None:
        logger.warning(
            "SCOPFLOW requires a contingency file (-ctgcfile). "
            "Set search.ctgc_file in config or use --ctgc on the CLI."
        )
    if cfg.search.ctgc_file is not None and not cfg.search.ctgc_file.exists():
        logger.warning(
            "Contingency file does not exist: %s", cfg.search.ctgc_file
        )

    if cfg.exago.mpi_np > 1 and cfg.search.application not in ("scopflow", "sopflow"):
        logger.warning(
            "mpi_np=%d is set but application '%s' only supports single-core "
            "IPOPT execution. mpi_np will be ignored. "
            "Only SCOPFLOW and SOPFLOW support multi-core via EMPAR.",
            cfg.exago.mpi_np, cfg.search.application,
        )

    if cfg.search.application == "tcopflow":
        if cfg.search.pload_profile is None:
            logger.warning(
                "TCOPFLOW requires an active load profile (-tcopflow_ploadprofile). "
                "Set search.pload_profile in config or use --pload-profile on the CLI."
            )
        if cfg.search.qload_profile is None:
            logger.warning(
                "TCOPFLOW requires a reactive load profile (-tcopflow_qloadprofile). "
                "Set search.qload_profile in config or use --qload-profile on the CLI."
            )
        if cfg.search.pload_profile is not None and not cfg.search.pload_profile.exists():
            logger.warning(
                "Active load profile does not exist: %s", cfg.search.pload_profile
            )
        if cfg.search.qload_profile is not None and not cfg.search.qload_profile.exists():
            logger.warning(
                "Reactive load profile does not exist: %s", cfg.search.qload_profile
            )
        if cfg.search.wind_profile is not None and not cfg.search.wind_profile.exists():
            logger.warning(
                "Wind generation profile does not exist: %s", cfg.search.wind_profile
            )

    if cfg.search.application == "sopflow":
        if cfg.search.scenario_file is None:
            logger.warning(
                "SOPFLOW requires a scenario file (-windgen). "
                "Set search.scenario_file in config or use --scenario-file on the CLI."
            )
        if cfg.search.scenario_file is not None and not cfg.search.scenario_file.exists():
            logger.warning(
                "Scenario file does not exist: %s", cfg.search.scenario_file
            )
        valid_solvers = {"IPOPT", "EMPAR"}
        if cfg.search.sopflow_solver not in valid_solvers:
            logger.warning(
                "Unknown SOPFLOW solver '%s' (expected one of %s)",
                cfg.search.sopflow_solver, valid_solvers,
            )
        if cfg.search.sopflow_solver == "EMPAR" and cfg.exago.mpi_np < 2:
            logger.warning(
                "SOPFLOW with EMPAR solver typically requires mpi_np >= 2 "
                "(currently mpi_np=%d).", cfg.exago.mpi_np,
            )

    if cfg.search.concurrent_pflow and cfg.search.application != "pflow":
        logger.warning(
            "concurrent_pflow is only applicable for the 'pflow' application; "
            "setting will be ignored for '%s'.", cfg.search.application,
        )
    if cfg.search.max_variants < 2:
        logger.warning(
            "max_variants=%d is below the minimum of 2; explore actions require at least 2 variants.",
            cfg.search.max_variants,
        )
    if cfg.search.max_variants > 16:
        logger.warning(
            "max_variants=%d is above 16; this may cause excessive prompt size and slow simulation.",
            cfg.search.max_variants,
        )
    if cfg.search.sweep_max_workers < 0:
        logger.warning(
            "sweep_max_workers=%d is negative; treating as auto (min(cpu_count, 16)).",
            cfg.search.sweep_max_workers,
        )

    study, fault = cfg.gridkit.study, cfg.gridkit.fault
    if cfg.gridkit.damping_method not in DAMPING_METHODS:
        raise ValueError(f"gridkit.damping_method must be {' or '.join(repr(m) for m in DAMPING_METHODS)}, "
                         f"not '{cfg.gridkit.damping_method}'")
    if cfg.gridkit.final_voltage_window_s < 0 or cfg.gridkit.final_voltage_margin_pu < 0:
        raise ValueError("gridkit.final_voltage_window_s and final_voltage_margin_pu must be >= 0")
    if cfg.gridkit.final_voltage_pre_fault_delta_pu < 0:
        raise ValueError("gridkit.final_voltage_pre_fault_delta_pu must be >= 0")
    if cfg.gridkit.final_voltage_pre_fault_delta_pu > 0.01:
        logger.warning("gridkit.final_voltage_pre_fault_delta_pu=%s pu is large; it is meant for tiny "
                       "post-fault movements of buses held at a limit (e.g. 1e-3).",
                       cfg.gridkit.final_voltage_pre_fault_delta_pu)
    if not 0 < cfg.gridkit.weak_bus_percentile < 100:
        raise ValueError("gridkit.weak_bus_percentile must be between 0 and 100")
    if cfg.gridkit.final_voltage_window_s >= study.tmax:
        logger.warning("gridkit.final_voltage_window_s=%s s is not shorter than the run (%s s).",
                       cfg.gridkit.final_voltage_window_s, study.tmax)
    if not 1 <= study.max_order <= 5:
        logger.warning("gridkit.study.max_order=%s is outside 1-5; GridKit will refuse to run.",
                       study.max_order)
    if study.dt_monitor <= 0:
        logger.warning("gridkit.study.dt_monitor=%s must be positive.", study.dt_monitor)
    if fault.start >= study.tmax:
        logger.warning("gridkit.fault.start=%s s is not before gridkit.study.tmax=%s s.",
                       fault.start, study.tmax)
