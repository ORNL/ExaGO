"""ParaEMT settings from the shared config (section ``paraemt``)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from agentigrid.config import AppConfig

WRAPPER = Path(__file__).resolve().parent / "wrapper" / "run_paraemt.py"
# ParaEMT commits the wrapper's time loop was checked against, step for step (by branch).
VERIFIED_COMMITS = {"main": "d79d735a4a587d56c5b88187d1a499195b6b2b84",
                    "develop": "ab6f7713c6152160fc36dbea508ca3e60e8f47b8"}


@dataclass(frozen=True)
class ParaemtSettings:
    main_dir: Optional[Path]
    develop_dir: Optional[Path]
    python: Optional[Path]
    timeout_s: float = 3600.0
    workers: int = 2
    ts: float = 5.0e-5
    ds_rate: int = 10
    tmax_s: float = 5.0
    wrapper: Path = WRAPPER

    @classmethod
    def from_config(cls, cfg: AppConfig) -> "ParaemtSettings":
        p = cfg.paraemt
        return cls(main_dir=p.main_dir, develop_dir=p.develop_dir, python=p.python,
                   timeout_s=float(p.timeout), workers=int(p.workers), ts=float(p.ts),
                   ds_rate=int(p.ds_rate), tmax_s=float(p.tmax))

    def missing(self) -> Optional[str]:
        """Why ParaEMT cannot run with these settings (None: it can)."""
        if self.main_dir is None or not (self.main_dir / "main_step1_simulation.py").exists():
            return f"ParaEMT main clone not found (paraemt.main_dir = {self.main_dir})"
        if self.python is None or not self.python.exists():
            return f"ParaEMT Python not found (paraemt.python = {self.python})"
        return None
