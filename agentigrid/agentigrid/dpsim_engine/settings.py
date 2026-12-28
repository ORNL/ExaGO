"""DPsim settings from the shared config (section ``dpsim``)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from agentigrid.config import AppConfig

WRAPPER = Path(__file__).resolve().parent / "wrapper" / "run_dpsim.py"


@dataclass(frozen=True)
class DpsimSettings:
    python: Optional[Path]
    timeout_s: float = 1800.0
    workers: int = 1
    domain: str = "EMT"
    ts: float = 5.0e-5
    tmax_s: float = 1.0
    wrapper: Path = WRAPPER

    @classmethod
    def from_config(cls, cfg: AppConfig) -> "DpsimSettings":
        d = cfg.dpsim
        return cls(python=d.python, timeout_s=float(d.timeout), workers=int(d.workers),
                   domain=str(d.domain), ts=float(d.ts), tmax_s=float(d.tmax))

    def missing(self) -> Optional[str]:
        if self.python is None:
            return "DPsim not configured (dpsim.python)"
        if not self.python.exists():
            return f"DPsim Python not found: {self.python}"
        return None
