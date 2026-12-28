"""EMT studies as the LLM asks for them: run length and events, in bus and generator numbers.

One format for every EMT backend. A study is::

    {"label": "fault at 5", "tmax_s": 3.0,
     "events": [{"type": "bus_fault", "bus": 5, "t_on_s": 1.0, "t_off_s": 1.15,
                 "phases": "abcg", "r_ohm": 0.01},
                {"type": "line_trip", "from": 4, "to": 5, "id": "1", "t_s": 1.15}]}

Event types (each backend says which it has):

  bus_fault  bus, t_on_s, t_off_s, phases (ag bg cg abg bcg cag ab bc ca abc abcg), r_ohm
  line_trip  from, to, id (optional), t_s
  gen_trip   bus, id (optional), t_s
  gov_step   bus, id (optional), t_s, delta_pu   (governor reference step)
  exc_step   bus, id (optional), t_s, delta_pu   (exciter voltage reference step)
  switch     device (the case's own switch id), t_s, open (true/false)

This module only checks the request's form. Whether a backend can do it, and on which
of its elements, is the backend's engine's decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

EVENT_TYPES = ("bus_fault", "line_trip", "gen_trip", "gov_step", "exc_step", "switch")
FAULT_PHASES = ("ag", "bg", "cg", "abg", "bcg", "cag", "ab", "bc", "ca", "abc", "abcg")
MAX_STUDIES = 16


class StudyError(ValueError):
    """The request is malformed (shown to the LLM as an error in its reply)."""


@dataclass(frozen=True)
class EmtEvent:
    type: str
    t_s: float                              # when it happens (bus_fault: t_on_s)
    bus: Optional[int] = None
    id: Optional[str] = None                # generator or line id
    to_bus: Optional[int] = None            # line_trip: the other end
    t_off_s: Optional[float] = None         # bus_fault: cleared
    phases: str = "abcg"                    # bus_fault
    r_ohm: float = 0.01                     # bus_fault: fault resistance per faulted path
    delta_pu: Optional[float] = None        # gov_step / exc_step
    device: Optional[str] = None            # switch
    open: Optional[bool] = None             # switch

    def describe(self) -> str:
        if self.type == "bus_fault":
            return (f"{self.phases.upper()} fault at bus {self.bus}, {self.t_s:g}-{self.t_off_s:g} s, "
                    f"R {self.r_ohm:g} ohm")
        if self.type == "line_trip":
            return f"line {self.bus}-{self.to_bus}{' ' + self.id if self.id else ''} trip at {self.t_s:g} s"
        if self.type == "gen_trip":
            return f"generator {self.bus}{' ' + self.id if self.id else ''} trip at {self.t_s:g} s"
        if self.type in ("gov_step", "exc_step"):
            what = "governor" if self.type == "gov_step" else "exciter"
            return (f"{what} reference step {self.delta_pu:+g} pu at generator {self.bus}"
                    f"{' ' + self.id if self.id else ''}, {self.t_s:g} s")
        return f"switch {self.device} {'opens' if self.open else 'closes'} at {self.t_s:g} s"


@dataclass(frozen=True)
class EmtStudy:
    label: str
    tmax_s: float
    events: tuple[EmtEvent, ...] = field(default_factory=tuple)

    def describe(self) -> str:
        ev = "; ".join(e.describe() for e in self.events) or "no event"
        return f"{self.label}: {self.tmax_s:g} s, {ev}"


def _num(d: dict, key: str, what: str, required: bool = True) -> Optional[float]:
    if key not in d or d[key] is None:
        if required:
            raise StudyError(f"{what}: \"{key}\" is missing")
        return None
    try:
        return float(d[key])
    except (TypeError, ValueError):
        raise StudyError(f"{what}: \"{key}\" must be a number, not {d[key]!r}") from None


def _int(d: dict, key: str, what: str) -> int:
    v = _num(d, key, what)
    if v != int(v):
        raise StudyError(f"{what}: \"{key}\" must be a bus number, not {d[key]!r}")
    return int(v)


def _id(d: dict) -> Optional[str]:
    v = d.get("id")
    return None if v is None or str(v).strip() == "" else str(v).strip()


def parse_event(d: Any, tmax_s: float, what: str) -> EmtEvent:
    if not isinstance(d, dict):
        raise StudyError(f"{what}: an event must be an object, not {d!r}")
    kind = str(d.get("type", "")).lower()
    if kind not in EVENT_TYPES:
        raise StudyError(f"{what}: unknown event type {d.get('type')!r}; one of {', '.join(EVENT_TYPES)}")
    what = f"{what} ({kind})"
    if kind == "bus_fault":
        t_on = _num(d, "t_on_s", what)
        t_off = _num(d, "t_off_s", what)
        if not 0 < t_on < t_off:
            raise StudyError(f"{what}: needs 0 < t_on_s < t_off_s")
        phases = str(d.get("phases", "abcg")).lower()
        if phases not in FAULT_PHASES:
            raise StudyError(f"{what}: phases must be one of {', '.join(FAULT_PHASES)}")
        r = _num(d, "r_ohm", what, required=False)
        if r is not None and r <= 0:
            raise StudyError(f"{what}: r_ohm must be > 0")
        ev = EmtEvent(kind, t_on, bus=_int(d, "bus", what), t_off_s=t_off, phases=phases,
                      r_ohm=0.01 if r is None else r)
    elif kind == "line_trip":
        ev = EmtEvent(kind, _num(d, "t_s", what), bus=_int(d, "from", what), to_bus=_int(d, "to", what),
                      id=_id(d))
    elif kind == "gen_trip":
        ev = EmtEvent(kind, _num(d, "t_s", what), bus=_int(d, "bus", what), id=_id(d))
    elif kind in ("gov_step", "exc_step"):
        ev = EmtEvent(kind, _num(d, "t_s", what), bus=_int(d, "bus", what), id=_id(d),
                      delta_pu=_num(d, "delta_pu", what))
    else:
        dev = str(d.get("device") or "").strip()
        if not dev:
            raise StudyError(f"{what}: \"device\" is missing")
        if not isinstance(d.get("open"), bool):
            raise StudyError(f"{what}: \"open\" must be true or false")
        ev = EmtEvent(kind, _num(d, "t_s", what), device=dev, open=d["open"])
    if not 0 < ev.t_s < tmax_s:
        raise StudyError(f"{what}: the event time {ev.t_s:g} s must be inside the run (0, {tmax_s:g} s)")
    if ev.t_off_s is not None and ev.t_off_s >= tmax_s:
        raise StudyError(f"{what}: t_off_s {ev.t_off_s:g} s must be before the end of the run ({tmax_s:g} s)")
    return ev


def parse_studies(data: dict, default_tmax_s: float) -> list[EmtStudy]:
    """The "studies" list of an EMT action (or one study given inline)."""
    raw = data.get("studies")
    if raw is None:
        raw = [{k: data[k] for k in ("label", "tmax_s", "events") if k in data}]
    if not isinstance(raw, list) or not raw:
        raise StudyError('"studies" must be a non-empty list of studies')
    if len(raw) > MAX_STUDIES:
        raise StudyError(f"at most {MAX_STUDIES} studies per action, not {len(raw)}")
    out = []
    for n, s in enumerate(raw, 1):
        if not isinstance(s, dict):
            raise StudyError(f"study {n}: must be an object")
        tmax = _num(s, "tmax_s", f"study {n}", required=False)
        tmax = default_tmax_s if tmax is None else tmax
        if tmax <= 0:
            raise StudyError(f"study {n}: tmax_s must be > 0")
        events = s.get("events") or []
        if not isinstance(events, list):
            raise StudyError(f"study {n}: \"events\" must be a list")
        evs = tuple(parse_event(e, tmax, f"study {n} event {k}") for k, e in enumerate(events, 1))
        out.append(EmtStudy(str(s.get("label") or f"study {n}"), tmax, evs))
    return out
