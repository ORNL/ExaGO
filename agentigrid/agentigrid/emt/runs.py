"""Running EMT studies: one process per study, several at a time, the same for every backend.

An engine (ParaEMT, GridKit EMT, DPsim) only says, for one study, how to start its
program (``prepare``: write the input files, return the command) and how to read what
came back (``collect``). This module runs the prepared studies in parallel (``workers``
at a time, each its own process, so nothing is shared between runs), keeps every run's
log, enforces the timeout, and computes the metrics.

A study the backend cannot do raises ``Skip`` in ``prepare``: it is reported as SKIPPED
with the reason and never run with another event in its place.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from agentigrid.emt.events import EmtStudy
from agentigrid.emt.results import EmtResult, metrics, metrics_text

logger = logging.getLogger("agentigrid.emt.runs")

OK, SKIPPED, FAILED = "ok", "SKIPPED", "FAILED"


class Skip(Exception):
    """The backend cannot do this study (reason in the message)."""


@dataclass
class Prepared:
    cmd: list[str]
    applied: list[str] = field(default_factory=list)     # what will be simulated, in the tool's terms
    env: Optional[dict[str, str]] = None


@dataclass
class RunOutcome:
    study: EmtStudy
    status: str
    reason: str = ""
    run_dir: Optional[Path] = None
    result: Optional[EmtResult] = None
    metrics: dict = field(default_factory=dict)
    applied: list[str] = field(default_factory=list)
    wall_s: float = 0.0

    def text(self) -> str:
        head = f"[{self.study.label}] {self.study.describe()}"
        if self.status == SKIPPED:
            return f"{head}\n  SKIPPED: {self.reason}"
        if self.status == FAILED:
            return f"{head}\n  FAILED after {self.wall_s:.1f} s: {self.reason}\n  Log: {self.run_dir}/run.log"
        body = "\n".join("  " + ln for ln in metrics_text(self.metrics).splitlines())
        sim = "".join(f"\n  Simulated: {a}" for a in self.applied)
        return f"{head}{sim}\n  Wall time {self.wall_s:.1f} s\n{body}"


class EmtEngine:
    """What a backend's engine provides. Subclasses set ``tool`` and the two methods."""

    tool: str = ""
    workers: int = 1
    timeout_s: float = 3600.0

    def prepare(self, study: EmtStudy, run_dir: Path) -> Prepared:
        raise NotImplementedError

    def collect(self, run_dir: Path) -> EmtResult:
        raise NotImplementedError


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")[:40] or "study"


def event_times(study: EmtStudy) -> tuple[Optional[float], Optional[float]]:
    """First and last event time (a fault's end counts as its last time)."""
    if not study.events:
        return None, None
    first = min(e.t_s for e in study.events)
    last = max(max(e.t_s, e.t_off_s or e.t_s) for e in study.events)
    return first, last


def _run_one(engine: EmtEngine, study: EmtStudy, run_dir: Path) -> RunOutcome:
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        prep = engine.prepare(study, run_dir)
    except Skip as exc:
        return RunOutcome(study, SKIPPED, str(exc), run_dir)
    t0 = time.monotonic()
    log = run_dir / "run.log"
    try:
        with log.open("w") as f:
            f.write("$ " + " ".join(prep.cmd) + "\n")
            f.flush()
            proc = subprocess.run(prep.cmd, cwd=run_dir, stdout=f, stderr=subprocess.STDOUT,
                                  env=prep.env, timeout=engine.timeout_s)
    except subprocess.TimeoutExpired:
        return RunOutcome(study, FAILED, f"timed out after {engine.timeout_s:g} s", run_dir,
                          applied=prep.applied, wall_s=time.monotonic() - t0)
    except OSError as exc:
        return RunOutcome(study, FAILED, f"could not start {prep.cmd[0]}: {exc}", run_dir,
                          applied=prep.applied, wall_s=time.monotonic() - t0)
    wall = time.monotonic() - t0
    try:
        res = engine.collect(run_dir)
    except Exception as exc:                          # noqa: BLE001 - reported, the other runs go on
        tail = log.read_text(errors="replace").strip().splitlines()[-3:]
        why = f"exit code {proc.returncode}; {exc}" + (f"; log ends: {' | '.join(tail)}" if tail else "")
        return RunOutcome(study, FAILED, why, run_dir, applied=prep.applied, wall_s=wall)
    if proc.returncode != 0:
        return RunOutcome(study, FAILED, f"exit code {proc.returncode}", run_dir, applied=prep.applied, wall_s=wall)
    res.wall_s = wall
    first, last = event_times(study)
    return RunOutcome(study, OK, run_dir=run_dir, result=res, metrics=metrics(res, first, last),
                      applied=prep.applied, wall_s=wall)


def run_studies(engine: EmtEngine, studies: list[EmtStudy], out_dir: Path,
                print_fn: Callable[[str], None] = lambda s: None) -> list[RunOutcome]:
    """Run *studies* with *engine*, ``engine.workers`` at a time; results in study order."""
    out_dir = Path(out_dir)
    dirs = [out_dir / f"run_{k:02d}_{_slug(s.label)}" for k, s in enumerate(studies, 1)]
    workers = max(1, min(int(engine.workers or 1), len(studies)))
    print_fn(f"[{engine.tool}] {len(studies)} run(s), {workers} at a time -> {out_dir}")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run_one, engine, s, d) for s, d in zip(studies, dirs)]
        outcomes = [f.result() for f in futures]
    for o in outcomes:
        print_fn(f"[{engine.tool}] {o.study.label}: {o.status}"
                 + (f" ({o.reason})" if o.reason else f" in {o.wall_s:.1f} s"))
    return outcomes


def thread_env(threads: Optional[int]) -> Optional[dict[str, str]]:
    """Our environment with the thread variables set (several runs share the cores)."""
    if threads is None:
        return None
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")
    return {**os.environ, **{n: str(threads) for n in names}}
