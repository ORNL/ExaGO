"""A GridKit EMT study file (``*.solver.json``) and the case it names (``*.case.json``).

The study file names the case and state files (relative to the study file) and holds
the run settings and the events. Events can only operate ``Switch`` devices that are in
the case (input ``open`` per phase: 1 open, 0 closed; a phase changes at its next
current zero), so this module lists the case's switches, buses and machines.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


class CaseError(ValueError):
    pass


@dataclass(frozen=True)
class Switch:
    id: str
    bus1: int
    bus2: int
    phases: int


@dataclass(frozen=True)
class EmtCase:
    study_file: Path
    case_file: Path
    state_file: Path | None
    name: str
    freq_hz: float
    bus_kv: dict[int, float]                 # line-to-line kV per bus
    monitored_buses: tuple[int, ...]         # buses with "v" monitored
    switches: dict[str, Switch]
    machines: tuple[str, ...]                # machine device ids
    monitored_machines: tuple[str, ...]      # machines with "omega" monitored
    machine_bus: dict[str, int] = field(default_factory=dict)   # machine id -> its bus

    def describe(self, max_items: int = 60) -> str:
        def cut(items):
            items = list(items)
            return ", ".join(items[:max_items]) + (f", ... ({len(items)} in all)" if len(items) > max_items else "")
        sw = cut(f"{s.id} ({s.bus1}-{s.bus2})" for s in self.switches.values()) or "none"
        return (f"GridKit EMT case {self.name} ({self.case_file.name}): {len(self.bus_kv)} buses "
                f"({len(self.monitored_buses)} with voltage recorded), {len(self.machines)} machines "
                f"({len(self.monitored_machines)} with speed recorded).\n"
                f"Switches (id, buses): {sw}\n"
                f"Buses with voltage recorded: {cut(str(b) for b in self.monitored_buses)}")


def load_study(study_file: Path) -> EmtCase:
    study_file = Path(study_file).resolve()
    if not study_file.exists():
        raise CaseError(f"GridKit EMT study file not found: {study_file}")
    study = json.loads(study_file.read_text())
    if "system_model_file" not in study:
        raise CaseError(f"{study_file.name} has no system_model_file (is it a GridKit EMT study file?)")
    loc = study_file.parent
    case_file = Path(study["system_model_file"])
    case_file = case_file if case_file.is_absolute() else loc / case_file
    if not case_file.exists():
        raise CaseError(f"GridKit EMT case file not found: {case_file}")
    state = study.get("state_file")
    state_file = None if not state else (Path(state) if Path(state).is_absolute() else loc / state)
    if state_file is not None and not state_file.exists():
        raise CaseError(f"GridKit EMT state file not found: {state_file}")
    case = json.loads(case_file.read_text())
    buses = case.get("buses") or []
    devices = case.get("devices") or []
    bus_kv = {int(b["number"]): float((b.get("params") or {}).get("kv", 0.0)) for b in buses}
    mon_buses = tuple(int(b["number"]) for b in buses if "v" in (b.get("mon") or []))
    switches = {}
    for d in devices:
        if d.get("class") == "Switch":
            t = d.get("terminals") or {}
            switches[str(d["id"])] = Switch(str(d["id"]), int(t.get("bus1", 0)), int(t.get("bus2", 0)),
                                            int((d.get("params") or {}).get("N", 3)))
    machines = tuple(str(d["id"]) for d in devices if d.get("class") == "Machine")
    mon_m = tuple(str(d["id"]) for d in devices if d.get("class") == "Machine" and "omega" in (d.get("mon") or []))
    header = case.get("header") or {}
    return EmtCase(study_file, case_file, state_file, str(header.get("case_name") or case_file.stem),
                   float((case.get("params") or {}).get("freq_base", 60.0)), bus_kv, mon_buses, switches,
                   machines, mon_m,
                   {str(d["id"]): int((d.get("terminals") or {}).get("bus", 0)) for d in devices
                    if d.get("class") == "Machine"})
