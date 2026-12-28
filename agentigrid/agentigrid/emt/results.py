"""What an EMT run gives back, the same for every backend, and the metrics computed from it.

Every parser turns its tool's files into an ``EmtResult``:

* ``bus_v``     bus voltage magnitude per bus number over time, pu. From three-phase
                waveforms it is the space-vector magnitude sqrt(2/3 (va^2 + vb^2 + vc^2))
                divided by the phase peak base, computed the same way for every tool;
* ``gen_speed`` machine rotor speed per generator over time, pu (key: the tool's own
                machine name, e.g. "1032 C" in ParaEMT, "1032_C_genrou" in GridKit EMT);
* ``gen_bus``   the bus each machine of ``gen_speed`` is connected to (to match machines
                between tools).

The metrics (``metrics``) are computed by AgentiGrid from these arrays alone, so the
same numbers mean the same thing whatever tool made them. AgentiGrid sets no pass/fail
limit for EMT runs: it reports the metrics (the EMT verdict text in the prompts is a placeholder for Selma).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

RECOVERY_PU = 0.9                     # reported: when every bus is back at or above this


def space_vector_magnitude(va, vb, vc, base_peak: float = 1.0) -> np.ndarray:
    """Magnitude of the three-phase space vector, in units of *base_peak* (the phase peak)."""
    va, vb, vc = (np.asarray(x, dtype=float) for x in (va, vb, vc))
    return np.sqrt(2.0 / 3.0 * (va * va + vb * vb + vc * vc)) / base_peak


@dataclass
class EmtResult:
    tool: str
    time: np.ndarray
    bus_v: dict[int, np.ndarray] = field(default_factory=dict)
    gen_speed: dict[str, np.ndarray] = field(default_factory=dict)
    gen_bus: dict[str, int] = field(default_factory=dict)
    wall_s: Optional[float] = None
    notes: list[str] = field(default_factory=list)


def _first_index_at_or_after(t: np.ndarray, t0: float) -> int:
    return int(min(np.searchsorted(t, t0, side="left"), len(t) - 1))


def metrics(res: EmtResult, first_event_s: Optional[float] = None,
            last_event_s: Optional[float] = None) -> dict:
    """Numbers from one run. Times in s, voltages and speeds in pu."""
    t = np.asarray(res.time, dtype=float)
    out: dict = {"samples": int(len(t)), "t_end_s": float(t[-1]) if len(t) else 0.0}
    if not len(t):
        return out
    if res.bus_v:
        buses = sorted(res.bus_v)
        v = np.vstack([np.asarray(res.bus_v[b], dtype=float) for b in buses])   # bus x time
        i0 = _first_index_at_or_after(t, first_event_s) if first_event_s is not None else 0
        pre = v[:, max(i0 - 1, 0)]
        after = v[:, i0:] if i0 < v.shape[1] else v[:, -1:]
        k_bus, k_t = np.unravel_index(np.argmin(after), after.shape)
        out.update(
            v_pre_min_pu=float(pre.min()), v_pre_min_bus=int(buses[int(np.argmin(pre))]),
            v_min_pu=float(after[k_bus, k_t]), v_min_bus=int(buses[k_bus]), v_min_t_s=float(t[i0 + k_t]),
            v_max_pu=float(after.max()), v_max_bus=int(buses[int(np.argmax(after.max(axis=1)))]),
            v_end_min_pu=float(v[:, -1].min()), v_end_min_bus=int(buses[int(np.argmin(v[:, -1]))]),
            v_end_max_pu=float(v[:, -1].max()), v_end_max_bus=int(buses[int(np.argmax(v[:, -1]))]),
        )
        if last_event_s is not None:
            i1 = _first_index_at_or_after(t, last_event_s)
            low = np.where((v[:, i1:] < RECOVERY_PU).any(axis=0))[0]
            if len(low) == 0:
                out["v_recovered_s"] = 0.0
            elif low[-1] + i1 == len(t) - 1:
                out["v_recovered_s"] = None          # still below at the end
            else:
                out["v_recovered_s"] = float(t[low[-1] + i1 + 1] - t[i1])
    if res.gen_speed:
        gens = sorted(res.gen_speed)
        w = np.vstack([np.asarray(res.gen_speed[g], dtype=float) for g in gens]) - 1.0
        k_g, k_t = np.unravel_index(np.argmax(np.abs(w)), w.shape)
        out.update(speed_dev_max_pu=float(w[k_g, k_t]), speed_dev_max_gen=gens[k_g],
                   speed_dev_max_t_s=float(t[k_t]),
                   speed_dev_end_max_pu=float(w[:, -1][np.argmax(np.abs(w[:, -1]))]),
                   speed_dev_end_gen=gens[int(np.argmax(np.abs(w[:, -1])))])
    return out


def metrics_text(m: dict) -> str:
    """The metrics as short lines for the LLM and the log (only what was computed)."""
    lines = []
    if "v_min_pu" in m:
        lines.append(f"Voltage before the first event: lowest {m['v_pre_min_pu']:.4f} pu at bus {m['v_pre_min_bus']}")
        lines.append(f"Voltage from the first event on: lowest {m['v_min_pu']:.4f} pu at bus {m['v_min_bus']} "
                     f"(t = {m['v_min_t_s']:.4f} s), highest {m['v_max_pu']:.4f} pu at bus {m['v_max_bus']}")
        lines.append(f"Voltage at the end ({m['t_end_s']:g} s): {m['v_end_min_pu']:.4f} pu (bus {m['v_end_min_bus']}) "
                     f"to {m['v_end_max_pu']:.4f} pu (bus {m['v_end_max_bus']})")
        if "v_recovered_s" in m:
            r = m["v_recovered_s"]
            lines.append(f"Every bus at or above {RECOVERY_PU} pu: "
                         + ("not by the end of the run" if r is None else f"{r:.4f} s after the last event"))
    if "speed_dev_max_pu" in m:
        lines.append(f"Largest machine speed deviation: {m['speed_dev_max_pu']:+.3e} pu at {m['speed_dev_max_gen']} "
                     f"(t = {m['speed_dev_max_t_s']:.4f} s); at the end {m['speed_dev_end_max_pu']:+.3e} pu "
                     f"at {m['speed_dev_end_gen']}")
    lines.append(f"Samples: {m.get('samples', 0)}, run length {m.get('t_end_s', 0):g} s")
    return "\n".join(lines)
