"""CLI entry point for AgentiGrid."""

from __future__ import annotations

import argparse
import logging
import sys
import threading
from dataclasses import fields, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from agentigrid import __version__
from agentigrid.backends.retry import EXIT_CODES
from agentigrid.config import AppConfig, get_default_config_path, load_config
from agentigrid.logging_setup import setup_logging

logger = logging.getLogger("agentigrid.cli")


def build_parser() -> argparse.ArgumentParser:
    """Build and return the argument parser."""
    parser = argparse.ArgumentParser(
        prog="agentigrid",
        description="AgentiGrid: LLM-driven iterative simulation for ExaGO",
    )
    parser.add_argument(
        "base_case",
        nargs="?",
        default=None,
        help="Path to MATPOWER .m base case file (not needed with --resume)",
    )
    parser.add_argument(
        "goal",
        nargs="?",
        default=None,
        help="Search goal in natural language (not needed with --resume)",
    )
    parser.add_argument(
        "--config",
        default=str(get_default_config_path()),
        help="Path to config YAML file (default: configs/default_config.yaml)",
    )
    parser.add_argument(
        "--backend",
        choices=["openai", "anthropic", "ollama", "ollama-cloud"],
        help="LLM backend: openai, anthropic, ollama, ollama-cloud",
    )
    parser.add_argument(
        "--model",
        help="Model name (overrides config)",
    )
    parser.add_argument(
        "--app",
        dest="application",
        choices=["opflow", "scopflow", "tcopflow", "sopflow", "dcopflow", "pflow"],
        help="ExaGO application: opflow, scopflow, tcopflow, sopflow, dcopflow, pflow",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        metavar="N",
        help="Maximum search iterations (default: 20)",
    )
    parser.add_argument(
        "--mode",
        choices=["accumulative", "fresh"],
        help="Iteration mode: accumulative, fresh",
    )
    parser.add_argument(
        "--search-mode",
        choices=["standard", "stress_test"],
        help="Search mode: standard (default) or stress_test (adversarial contingency exploration)",
    )
    parser.add_argument(
        "--gic",
        dest="gic_file",
        help="Path to .gic file (optional)",
    )
    parser.add_argument(
        "--ctgc",
        dest="ctgc_file",
        help="Path to .cont contingency file (required for SCOPFLOW)",
    )
    parser.add_argument(
        "--pload-profile",
        dest="pload_profile",
        help="Path to active load profile CSV (required for TCOPFLOW)",
    )
    parser.add_argument(
        "--qload-profile",
        dest="qload_profile",
        help="Path to reactive load profile CSV (required for TCOPFLOW)",
    )
    parser.add_argument(
        "--wind-profile",
        dest="wind_profile",
        help="Path to wind generation profile CSV (optional, TCOPFLOW only)",
    )
    parser.add_argument(
        "--tcopflow-duration",
        dest="tcopflow_duration",
        type=float,
        help="TCOPFLOW duration in hours (default: 1.0)",
    )
    parser.add_argument(
        "--tcopflow-dt",
        dest="tcopflow_dT",
        type=float,
        help="TCOPFLOW time-step in minutes (default: 60)",
    )
    parser.add_argument(
        "--tcopflow-iscoupling",
        dest="tcopflow_iscoupling",
        type=int,
        choices=[0, 1],
        help="TCOPFLOW generator ramp coupling: 1=on (default), 0=off",
    )
    parser.add_argument(
        "--scenario-file",
        dest="scenario_file",
        help="Path to wind scenario CSV file (required for SOPFLOW)",
    )
    parser.add_argument(
        "--sopflow-solver",
        dest="sopflow_solver",
        choices=["IPOPT", "EMPAR"],
        help="SOPFLOW solver: IPOPT (default) or EMPAR",
    )
    parser.add_argument(
        "--sopflow-iscoupling",
        dest="sopflow_iscoupling",
        type=int,
        choices=[0, 1],
        help="SOPFLOW first/second stage coupling: 0=off (default), 1=on",
    )
    parser.add_argument(
        "--np",
        dest="mpi_np",
        type=int,
        help="Number of MPI processes for ExaGO (default: 1). SCOPFLOW and SOPFLOW support multi-core via EMPAR.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=None,
        help="Enable detailed output",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        default=None,
        help="Suppress per-iteration progress output (only show final summary)",
    )
    parser.add_argument(
        "--resume",
        metavar="DIR",
        help="Resume a saved session from the given directory",
    )
    parser.add_argument(
        "--save-on-stop",
        action="store_true",
        help="Automatically save session state when stopped (via 'stop' command or Ctrl+C)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse config and validate without running (for testing setup)",
    )
    parser.add_argument(
        "--benchmark-opflow",
        action="store_true",
        default=None,
        help="After PFLOW search, run OPFLOW on the base case and compare results",
    )
    parser.add_argument(
        "--concurrent-pflow",
        action="store_true",
        default=None,
        help="Enable concurrent explore/select for PFLOW search",
    )
    parser.add_argument(
        "--max-variants",
        type=int,
        default=None,
        help="Max variants per explore action (default: 8, range: 2-16)",
    )
    parser.add_argument(
        "--load-factor",
        dest="load_factor",
        type=float,
        default=None,
        help="Session-level load scaling factor for PFLOW (e.g., 1.23). Auto-injected into every run.",
    )
    parser.add_argument(
        "--set",
        dest="set_overrides",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="Override any config value via dotted key, e.g. "
             "--set report.network_summary_max_generators=40 (repeatable)",
    )
    parser.add_argument(
        "--tool",
        choices=["exago", "gridkit", "hil", "router"],
        default="exago",
        help="Simulation tool: exago (steady state, .m case), gridkit "
             "(transient stability, .case.json case), hil (switching on a Typhoon "
             "virtual HIL, Typhoon .tse model) or router (the goal only: the agent "
             "chooses the tools and their cases from the goal and the configured backends, "
             "then switches between the tools as the goal asks). Default: exago",
    )
    parser.add_argument(
        "--hil-model",
        default=None,
        metavar="TSE",
        help="router --watch-scenario: the Typhoon schematic (.tse) to watch (overrides hil.model)",
    )
    parser.add_argument(
        "--watch-scenario",
        default=None,
        metavar="JSON",
        help="router: watch a running HIL (no ExaGO): the scenario file with the report "
             "interval, the duration and the SCADA inputs to set at fixed times; give only the goal",
    )
    parser.add_argument(
        "--from-exago",
        action="store_true",
        default=False,
        help="GridKit and HIL: start from (GridKit) or compare with (HIL) the most "
             "recent ExaGO steady state (last simulation of the newest journal in "
             "workdir/exago), for every study. Without it, the LLM chooses per study "
             "(start_from), e.g. when the goal asks for the most recent steady state.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def _coerce_override_value(raw: str) -> Any:
    """Coerce a --set string value to None/int/float/bool, else leave as string.

    Only ``null`` means None (as in YAML); ``none`` stays a string because it is a
    real value for some keys (``exago.save_solutions``, ``llm.reasoning_effort``).
    """
    low = raw.strip().lower()
    if low == "null":
        return None
    if low in ("true", "false"):
        return low == "true"
    for caster in (int, float):
        try:
            return caster(raw)
        except ValueError:
            continue
    return raw


def _cli_overrides(args: argparse.Namespace) -> dict[str, Any]:
    """Convert CLI arguments into dot-notation config overrides."""
    overrides: dict[str, Any] = {}
    if args.backend is not None:
        overrides["llm.backend"] = args.backend
    if args.model is not None:
        overrides["llm.model"] = args.model
    if args.application is not None:
        overrides["search.application"] = args.application
    if args.max_iter is not None:
        overrides["search.max_iterations"] = args.max_iter
    if args.mode is not None:
        overrides["search.default_mode"] = args.mode
    if args.gic_file is not None:
        overrides["search.gic_file"] = args.gic_file
    if args.ctgc_file is not None:
        overrides["search.ctgc_file"] = args.ctgc_file
    if getattr(args, "pload_profile", None) is not None:
        overrides["search.pload_profile"] = args.pload_profile
    if getattr(args, "qload_profile", None) is not None:
        overrides["search.qload_profile"] = args.qload_profile
    if getattr(args, "wind_profile", None) is not None:
        overrides["search.wind_profile"] = args.wind_profile
    if getattr(args, "tcopflow_duration", None) is not None:
        overrides["search.tcopflow_duration"] = args.tcopflow_duration
    if getattr(args, "tcopflow_dT", None) is not None:
        overrides["search.tcopflow_dT"] = args.tcopflow_dT
    if getattr(args, "tcopflow_iscoupling", None) is not None:
        overrides["search.tcopflow_iscoupling"] = args.tcopflow_iscoupling
    if args.scenario_file is not None:
        overrides["search.scenario_file"] = args.scenario_file
    if getattr(args, "sopflow_solver", None) is not None:
        overrides["search.sopflow_solver"] = args.sopflow_solver
    if getattr(args, "sopflow_iscoupling", None) is not None:
        overrides["search.sopflow_iscoupling"] = args.sopflow_iscoupling
    if args.mpi_np is not None:
        overrides["exago.mpi_np"] = args.mpi_np
    if args.search_mode is not None:
        overrides["search.search_mode"] = args.search_mode
    if getattr(args, "benchmark_opflow", None):
        overrides["search.benchmark_opflow"] = True
    if getattr(args, "concurrent_pflow", None):
        overrides["search.concurrent_pflow"] = True
    if getattr(args, "max_variants", None) is not None:
        overrides["search.max_variants"] = args.max_variants
    if getattr(args, "load_factor", None) is not None:
        overrides["search.load_factor"] = args.load_factor
    if args.verbose is not None:
        overrides["output.verbose"] = args.verbose
    # base_case is set via positional arg (may be None if --resume is used)
    if args.base_case is not None:
        overrides["search.base_case"] = args.base_case
    # Generic dotted overrides (applied last so they win over the typed flags).
    for item in getattr(args, "set_overrides", None) or []:
        if "=" not in item:
            raise SystemExit(f"--set expects KEY=VALUE, got: {item!r}")
        key, _, value = item.partition("=")
        overrides[key.strip()] = _coerce_override_value(value)
    return overrides


def _print_config(cfg: AppConfig) -> None:
    """Pretty-print the resolved configuration."""
    def _section(name: str, obj: Any) -> None:
        print(f"\n  [{name}]")
        for f in fields(obj):
            print(f"    {f.name}: {getattr(obj, f.name)}")

    print("Resolved configuration:")
    _section("exago", cfg.exago)
    _section("data", cfg.data)
    _section("llm", cfg.llm)
    _section("search", cfg.search)
    _section("output", cfg.output)
    print()


def _print_banner(cfg: AppConfig, goal: str) -> None:
    """Print a startup banner with key settings."""
    print("=" * 60)
    print("  AgentiGrid — LLM-driven iterative simulation for ExaGO")
    print(f"  Version {__version__}")
    print("=" * 60)
    print(f"  Backend:        {cfg.llm.backend}")
    print(f"  Model:          {cfg.llm.model}")
    print(f"  Application:    {cfg.search.application}")
    print(f"  Base case:      {cfg.search.base_case}")
    print(f"  Goal:           {goal}")
    print(f"  Max iterations: {cfg.search.max_iterations}")
    print(f"  Mode:           {cfg.search.default_mode}")
    print("=" * 60)
    print()


def _start_stdin_listener(controller) -> None:
    """Start a background daemon thread that reads steering directives from stdin.

    Only called when stdin is a TTY (interactive terminal).
    """
    def _listen():
        print(
            "\n[Steering] Interactive steering active. Commands:\n"
            "  <text>         → inject directive (augment mode)\n"
            "  replace: <text>→ inject directive (replace mode)\n"
            "  pause          → pause at next iteration boundary\n"
            "  resume         → resume paused search\n"
            "  stop           → request graceful stop\n"
            "  save           → save session to disk\n"
            "  status         → show current steering state\n"
        )
        while True:
            try:
                line = input()
            except EOFError:
                break
            line = line.strip()
            if not line:
                continue
            lower = line.lower()
            if lower == "pause":
                controller.pause()
                print("[Steering] Paused. Type 'resume' to continue, or enter a directive to auto-resume.")
            elif lower == "resume":
                controller.resume()
                print("[Steering] Resumed.")
            elif lower == "stop":
                controller.request_stop()
                print("[Steering] Stop requested.")
            elif lower == "save":
                stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                save_dir = controller._config.output.workdir / f"saved_session_{stamp}"
                controller.save_session(save_dir)
                print(f"[Steering] Session saved to: {save_dir}")
            elif lower == "status":
                directives = controller.steering_history
                print(
                    f"[Steering] Status: "
                    f"paused={controller.is_paused()}, "
                    f"directives_injected={len(directives)}"
                )
                for d in directives[-3:]:
                    print(f"  iter {d['iteration']} [{d['mode'].upper()}]: {d['directive'][:60]}")
            elif lower.startswith("replace:"):
                directive = line[8:].strip()
                if directive:
                    controller.inject_steering(directive, mode="replace")
                    if controller.is_paused():
                        controller.resume()
                    print(f"[Steering] Directive queued: '{directive[:60]}' (mode=replace)")
            else:
                controller.inject_steering(line, mode="augment")
                if controller.is_paused():
                    controller.resume()
                print(f"[Steering] Directive queued: '{line[:60]}' (mode=augment)")

    t = threading.Thread(target=_listen, name="steering-listener", daemon=True)
    t.start()


# Session endings that are failures: exit 1 (API errors: EXIT_CODES, 3 and 4).
_FAILED_ENDINGS = ("base_case_failed", "parse_failures")


def exit_for_termination(termination: str) -> None:
    """Exit with the code for how a session ended: 3 api_error, 4 quota_exhausted,
    1 other failures; return (exit 0) for completed / max_iterations / user_stopped."""
    if termination in EXIT_CODES:
        sys.exit(EXIT_CODES[termination])
    if termination in _FAILED_ENDINGS:
        sys.exit(1)


def run_search(cfg: AppConfig, goal: str, quiet: bool = False) -> None:
    """Run the LLM-driven search loop."""
    from agentigrid.exago_engine.agent_loop import AgentLoopController

    controller = AgentLoopController(cfg, quiet=quiet)

    # Start interactive steering listener if running in a TTY
    if sys.stdin.isatty():
        _start_stdin_listener(controller)

    session = controller.run(cfg.search.base_case, goal)
    exit_for_termination(session.termination_reason)


def exago_output(cfg: AppConfig) -> AppConfig:
    """ExaGO runs write to an ``exago/`` subfolder of the output folders,
    as GridKit runs write to ``gridkit/``."""
    return replace(cfg, output=replace(
        cfg.output,
        workdir=Path(cfg.output.workdir) / "exago",
        logs_dir=Path(cfg.output.logs_dir) / "exago",
    ))


def run_gridkit(cfg: AppConfig, args: argparse.Namespace) -> None:
    """Run a GridKit transient-stability study (``--tool gridkit``)."""
    from agentigrid.gridkit_engine.agent_loop import GridkitAgentLoop
    from agentigrid.gridkit_engine.settings import GridkitSettings

    if args.resume:
        raise SystemExit("--resume is not available with --tool gridkit yet")
    settings = GridkitSettings.from_config(cfg)
    setup_logging(settings.logs_dir, verbose=cfg.output.verbose)
    case_file = Path(args.base_case) if args.base_case else None
    if case_file is None or args.goal is None:
        raise SystemExit("base_case (GridKit .case.json) and goal are required")
    if not case_file.exists():
        logger.error("Case file does not exist: %s", case_file)
        sys.exit(1)
    from agentigrid.gridkit_engine.from_exago import (
        SteadyStateError, find_latest_steady_state,
    )

    steady_state = None
    if args.from_exago:
        try:
            steady_state = find_latest_steady_state(exago_output(cfg).output.workdir)
        except SteadyStateError as exc:
            logger.error("%s", exc)
            sys.exit(1)
    if args.dry_run:
        print(f"GridKit settings: {settings}")
        if steady_state:
            print(f"Start from: {steady_state.describe()}")
        return
    quiet = getattr(args, "quiet", False) or False
    if not quiet:
        print("=" * 60)
        print("  AgentiGrid — transient stability with GridKit")
        print("=" * 60)
        print(f"  Backend:        {cfg.llm.backend} ({cfg.llm.model})")
        print(f"  Case:           {case_file}")
        print(f"  Goal:           {args.goal}")
        print(f"  Max iterations: {settings.max_iterations}")
        print("=" * 60)
    from agentigrid.gridkit_parsers.case_parser import CaseFileError

    try:
        session = GridkitAgentLoop(cfg, settings=settings, quiet=quiet).run(
            case_file, args.goal, steady_state=steady_state)
    except (FileNotFoundError, CaseFileError, SteadyStateError) as exc:
        logger.error("%s", exc)
        sys.exit(1)
    exit_for_termination(session.termination_reason)


def run_hil(cfg: AppConfig, args: argparse.Namespace) -> None:
    """Run a hardware-in-the-loop switching study (``--tool hil``)."""
    from agentigrid.hil_engine.agent_loop import HilAgentLoop
    from agentigrid.hil_engine.network import ModelError, load_network
    from agentigrid.hil_engine.settings import HilSettings

    if args.resume:
        raise SystemExit("--resume is not available with --tool hil")
    model = Path(args.base_case) if args.base_case else cfg.hil.model
    settings = HilSettings.from_config(cfg, model=model)
    setup_logging(settings.logs_dir, verbose=cfg.output.verbose)
    if model is None or args.goal is None:
        raise SystemExit("A Typhoon model (.tse, as base_case or hil.model) and a goal are required")
    if not Path(model).exists():
        logger.error("Typhoon model does not exist: %s", model)
        sys.exit(1)
    if args.dry_run:
        net = load_network(model)
        print(f"HIL settings: {settings}")
        print(f"Ties: {net.tie_names()}")
        return
    quiet = getattr(args, "quiet", False) or False
    if not quiet:
        print("=" * 60)
        print("  AgentiGrid — switching on the HIL (Typhoon virtual HIL)")
        print("=" * 60)
        print(f"  Backend:        {cfg.llm.backend} ({cfg.llm.model})")
        print(f"  Model:          {model}")
        print(f"  Goal:           {args.goal}")
        print(f"  Max iterations: {settings.max_iterations}")
        print("=" * 60)
    try:
        session = HilAgentLoop(cfg, settings=settings, quiet=quiet).run(
            model, args.goal, from_exago=args.from_exago)
    except ModelError as exc:
        logger.error("%s", exc)
        sys.exit(1)
    if session.termination_reason in EXIT_CODES:
        sys.exit(EXIT_CODES[session.termination_reason])      # 3 api_error, 4 quota_exhausted
    if session.termination_reason in ("parse_failures", "hil_error"):
        sys.exit(1)


def run_router(cfg: AppConfig, args: argparse.Namespace) -> None:
    """One goal, several tools (``--tool router "<goal>"``): the LLM chooses the tools and
    their cases at turn 0 from the configured backends (router_engine/selection.py)."""
    from agentigrid.backends import create_backend
    from agentigrid.hil_engine.network import ModelError
    from agentigrid.router_engine import selection
    from agentigrid.router_engine.agent_loop import DEFAULT_MAX_TURNS, RouterAgentLoop

    if args.resume:
        raise SystemExit("--resume is not available with --tool router")
    if args.watch_scenario:
        return _run_router_watch(cfg, args)
    goal = args.goal or args.base_case          # the goal is the only argument
    if not goal or (args.goal and args.base_case):
        raise SystemExit('--tool router takes the goal only: agentigrid --tool router "<goal>" '
                         "(name cases in the goal, or set cases_dir per tool in the config)")
    max_turns = args.max_iter if args.max_iter is not None else DEFAULT_MAX_TURNS
    setup_logging(Path(cfg.output.logs_dir) / "router", verbose=cfg.output.verbose)
    quiet = getattr(args, "quiet", False) or False
    offers = selection.catalog(cfg)
    if args.dry_run:
        print("\n".join(o.text() for o in offers))
        print(f"Turn limit: {max_turns}")
        return
    backend = create_backend(cfg.llm)
    if not quiet:
        print("=" * 60)
        print("  AgentiGrid — one goal, several tools (router)")
        print("=" * 60)
        print(f"  Backend:     {cfg.llm.backend} ({cfg.llm.model})")
        print(f"  Available:   {', '.join(o.key for o in offers if o.available) or 'none'}")
        print(f"  Goal:        {goal}")
        print(f"  Turn limit:  {max_turns}")
        print("=" * 60)
    loop = RouterAgentLoop(cfg, max_turns=max_turns, backend=backend, quiet=quiet, offers=offers,
                           adapter_factory=lambda sel: selection.make_adapters(cfg, sel, backend))
    try:
        session = loop.run(goal)
    except ModelError as exc:
        logger.error("%s", exc)
        sys.exit(1)
    _exit_for_router(session.termination_reason)


def _exit_for_router(termination: str) -> None:
    """Exit code of a router session: 3 api_error, 4 quota_exhausted, 1 other failures."""
    if termination in EXIT_CODES:
        sys.exit(EXIT_CODES[termination])
    if termination in ("parse_failures", "error", "no_capable_tool", "selection_failed"):
        sys.exit(1)


def _run_router_watch(cfg: AppConfig, args: argparse.Namespace) -> None:
    """``--tool router --watch-scenario <json> --hil-model <tse> "<goal>"``: watch a running HIL, no ExaGO."""
    from agentigrid.backends import create_backend
    from agentigrid.hil_engine.network import ModelError
    from agentigrid.hil_engine.settings import HilSettings
    from agentigrid.router_engine.adapters.hil_watch import HilWatchAdapter, WatchScenario
    from agentigrid.router_engine.agent_loop import DEFAULT_MAX_TURNS, RouterAgentLoop

    goal = args.goal or args.base_case          # only the goal is given in watch mode
    if not goal or (args.goal and args.base_case):
        raise SystemExit("--watch-scenario: give the goal only (no ExaGO case) and --hil-model")
    hil_model = Path(args.hil_model) if args.hil_model else cfg.hil.model
    if not hil_model:
        raise SystemExit("--watch-scenario needs --hil-model (or hil.model in the config)")
    scenario = WatchScenario.load(Path(args.watch_scenario))
    max_turns = args.max_iter if args.max_iter is not None else max(DEFAULT_MAX_TURNS, scenario.n_reports + 6)
    setup_logging(Path(cfg.output.logs_dir) / "router", verbose=cfg.output.verbose)
    quiet = getattr(args, "quiet", False) or False
    settings = HilSettings.from_config(cfg, model=hil_model, rest_state="stopped")
    adapter = HilWatchAdapter(Path(hil_model), settings, scenario)
    if args.dry_run:
        print(f"{adapter.title}: {adapter.ready() or 'ready'}")
        print(f"Scenario: {scenario.name}, {scenario.n_reports} reports every {scenario.report_interval_s:g} s")
        print(f"Turn limit: {max_turns}")
        return
    backend = create_backend(cfg.llm)
    if not quiet:
        print("=" * 60)
        print("  AgentiGrid — watch a running HIL (router, no ExaGO)")
        print("=" * 60)
        print(f"  Backend:     {cfg.llm.backend} ({cfg.llm.model})")
        print(f"  HIL model:   {hil_model}")
        print(f"  Scenario:    {args.watch_scenario}")
        print(f"  Goal:        {goal}")
        print(f"  Turn limit:  {max_turns}")
        print("=" * 60)
    loop = RouterAgentLoop(cfg, [adapter], max_turns=max_turns, backend=backend, quiet=quiet)
    try:
        session = loop.run(goal)
    except ModelError as exc:
        logger.error("%s", exc)
        sys.exit(1)
    _exit_for_router(session.termination_reason)


def run_regenerate_report(argv: list[str] | None = None) -> None:
    """Offline `regenerate-report` subcommand: rebuild analysis+PDF from a journal.

    Reads a saved journal export (top-level export_json schema) and renders the
    PDF without re-solving. ``--no-analysis`` skips the LLM classification and
    renders from deterministic journal data only.
    """
    from agentigrid.backends import create_backend
    from agentigrid.exago_engine.regenerate_report import regenerate_from_journal

    sub = argparse.ArgumentParser(
        prog="agentigrid regenerate-report",
        description="Regenerate analysis + PDF from a saved journal export (offline; no ExaGO).",
    )
    sub.add_argument("--journal", required=True, help="Path to the export_json journal file")
    sub.add_argument("--config", default="configs/default_config.yaml",
                     help="Path to config YAML file (default: configs/default_config.yaml)")
    sub.add_argument("--out", required=True, help="Output directory for the PDF")
    sub.add_argument("--goal", required=True, help="Original natural-language search goal")
    sub.add_argument("--backend", choices=["openai", "anthropic", "ollama", "ollama-cloud"],
                     help="LLM backend (overrides config; only used unless --no-analysis)")
    sub.add_argument("--model", help="Model name (overrides config)")
    sub.add_argument("--no-analysis", action="store_true",
                     help="Render from deterministic journal data only (no LLM call)")
    args = sub.parse_args(argv)

    overrides: dict[str, Any] = {}
    if args.backend:
        overrides["llm.backend"] = args.backend
    if args.model:
        overrides["llm.model"] = args.model
    cfg = exago_output(load_config(Path(args.config), cli_overrides=overrides))
    setup_logging(cfg.output.logs_dir, verbose=cfg.output.verbose)

    generate_analysis = not args.no_analysis
    backend = create_backend(cfg.llm) if generate_analysis else None

    out_path = regenerate_from_journal(
        journal_json_path=Path(args.journal),
        config=cfg,
        backend=backend,
        out_dir=Path(args.out),
        goal=args.goal,
        generate_analysis=generate_analysis,
    )
    print(f"Report regenerated: {out_path}")


def run_backends(argv: list[str] | None = None) -> None:
    """``agentigrid backends``: which simulators AgentiGrid knows and which can be used here.

    Looks only (files, clones, Python imports); starts no simulator."""
    from agentigrid.router_engine import registry

    parser = argparse.ArgumentParser(
        prog="agentigrid backends",
        description="List the simulators AgentiGrid knows and whether each is installed "
                    "and operable on this machine with this config. Starts no simulator.")
    parser.add_argument("--config", default=str(get_default_config_path()),
                        help="Path to YAML config file")
    parser.add_argument("--json", action="store_true", help="Print the full result as JSON")
    parser.add_argument("--brief", action="store_true", help="Print the table only")
    parser.add_argument("only", nargs="*", metavar="BACKEND",
                        help=f"Scan only these: {', '.join(b.key for b in registry.BACKENDS)}")
    args = parser.parse_args(argv)
    unknown = [k for k in args.only if k not in {b.key for b in registry.BACKENDS}]
    if unknown:
        parser.error(f"unknown backend(s): {', '.join(unknown)}")
    cfg = load_config(Path(args.config))
    results = registry.scan(cfg, args.only or None)
    print(registry.report_json(results) if args.json else
          registry.format_report(results, details=not args.brief))


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "regenerate-report":
        run_regenerate_report(argv[1:])
        return
    if argv and argv[0] == "backends":
        run_backends(argv[1:])
        return

    parser = build_parser()
    args = parser.parse_args(argv)

    # Validate required positional args when not in resume mode
    if not args.resume and not getattr(args, "dry_run", False) and args.tool != "router":
        if args.base_case is None or args.goal is None:
            parser.error("base_case and goal are required (unless --resume is used)")

    overrides = _cli_overrides(args)
    cfg = load_config(Path(args.config), cli_overrides=overrides)

    if args.tool == "gridkit":
        run_gridkit(cfg, args)
        return
    if args.tool == "hil":
        run_hil(cfg, args)
        return
    if args.tool == "router":
        run_router(cfg, args)
        return
    cfg = exago_output(cfg)

    # Set up logging
    verbose = cfg.output.verbose
    setup_logging(cfg.output.logs_dir, verbose=verbose)

    logger.debug("CLI arguments: %s", args)

    # Validate base case (only when not resuming)
    if not args.resume and cfg.search.base_case and not cfg.search.base_case.exists():
        if args.dry_run:
            logger.warning("Base case file does not exist: %s (dry-run, continuing)", cfg.search.base_case)
        else:
            logger.error("Base case file does not exist: %s", cfg.search.base_case)
            sys.exit(1)

    if args.dry_run:
        _print_config(cfg)
        logger.info("Dry-run complete — exiting.")
        return

    quiet = getattr(args, "quiet", False) or False

    # Resume mode
    if args.resume:
        resume_dir = Path(args.resume)
        if not resume_dir.exists():
            logger.error("Resume directory does not exist: %s", resume_dir)
            sys.exit(1)
        if not quiet:
            print(f"Resuming session from: {resume_dir}")
        from agentigrid.exago_engine.agent_loop import AgentLoopController
        controller = AgentLoopController(cfg, quiet=quiet)
        if sys.stdin.isatty():
            _start_stdin_listener(controller)
        session = controller.resume_from(resume_dir)
        exit_for_termination(session.termination_reason)
        return

    if not quiet:
        _print_banner(cfg, args.goal)
    run_search(cfg, args.goal, quiet=quiet)


if __name__ == "__main__":
    main()
