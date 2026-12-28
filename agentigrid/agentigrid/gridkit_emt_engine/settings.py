"""GridKit EMT settings from the shared config (section ``gridkit_emt``)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from agentigrid.config import AppConfig


@dataclass(frozen=True)
class GridkitEmtSettings:
    binary: Optional[Path]
    timeout_s: float = 3600.0
    workers: int = 1
    threads: Optional[int] = 1
    tmax_s: float = 5.0
    dt_monitor_s: float = 5.0e-4
    rel_tol: float = 1.0e-4
    abs_tol: Optional[float] = None

    @classmethod
    def from_config(cls, cfg: AppConfig) -> "GridkitEmtSettings":
        g = cfg.gridkit_emt
        return cls(binary=g.transient_simulation, timeout_s=float(g.timeout), workers=int(g.workers),
                   threads=g.threads, tmax_s=float(g.tmax), dt_monitor_s=float(g.dt_monitor),
                   rel_tol=float(g.rel_tol), abs_tol=None if g.abs_tol is None else float(g.abs_tol))

    def missing(self) -> Optional[str]:
        if self.binary is None:
            return "GridKit EMT not configured (gridkit_emt.binary_dir)"
        if not self.binary.exists():
            return f"TransientSimulation not found at {self.binary}"
        return None
